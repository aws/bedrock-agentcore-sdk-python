"""Client for interacting with the Code Interpreter sandbox service.

This module provides a client for the AWS Code Interpreter sandbox, allowing
applications to start, stop, and invoke code execution in a managed sandbox environment.
"""

import logging
import re
import shlex
import uuid
from contextlib import contextmanager
from typing import Any, Dict, Generator, List, Optional, Union

import boto3
from botocore.config import Config

from bedrock_agentcore._utils.endpoints import CP_ENDPOINT_OVERRIDE, DP_ENDPOINT_OVERRIDE
from bedrock_agentcore._utils.user_agent import build_user_agent_suffix

from .config import Certificate

DEFAULT_IDENTIFIER = "aws.codeinterpreter.v1"

# Allowlist for pip package specifiers. The extras group is restricted to valid
# extra names (comma-separated identifiers) rather than allowing arbitrary
# characters, so only well-formed package specifiers are accepted.
VALID_PACKAGE_NAME = re.compile(
    r"^[a-zA-Z0-9]([a-zA-Z0-9._-]*[a-zA-Z0-9])?(\[[a-zA-Z0-9._,\-]*\])?(==|>=|<=|!=|~=|>|<)?[a-zA-Z0-9.*]*$"
)
DEFAULT_TIMEOUT = 900


def _to_dict(obj):
    """Convert an object to a dict, calling to_dict() if available."""
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    return obj


def _disable_invoke_retry(response: Any = None, **kwargs: Any) -> Optional[bool]:
    """Disable automatic botocore retries for InvokeCodeInterpreter, except when throttled.

    A throttled request (HTTP 429) is rejected before the command runs, so it is safe to resend:
    returning None leaves the decision to botocore's own retry handler. After a timeout or a
    server error the command may already have run.
    """
    if response is not None and response[0].status_code == 429:
        return None
    return False


class CodeInterpreter:
    """Client for interacting with the AWS Code Interpreter sandbox service.

    This client handles the session lifecycle and method invocation for
    Code Interpreter sandboxes, providing an interface to execute code
    in a secure, managed environment.

    Attributes:
        region (str): The AWS region being used.
        control_plane_client: The boto3 client for control plane operations.
        data_plane_service_name (str): AWS service name for the data plane.
        client: The boto3 client for interacting with the service.
        identifier (str, optional): The code interpreter identifier.
        session_id (str, optional): The active session ID.

    Basic Usage:
        >>> from bedrock_agentcore.tools.code_interpreter_client import CodeInterpreter
        >>>
        >>> client = CodeInterpreter('us-west-2')
        >>> client.start()
        >>>
        >>> # Execute code
        >>> result = client.execute_code("print('Hello, World!')")
        >>>
        >>> # Install packages
        >>> client.install_packages(['pandas', 'matplotlib'])
        >>>
        >>> # Upload and process data
        >>> client.upload_file('data.csv', csv_content, description='Sales data')
        >>>
        >>> client.stop()

    Context Manager Usage:
        >>> from bedrock_agentcore.tools.code_interpreter_client import code_session
        >>>
        >>> with code_session('us-west-2') as client:
        ...     client.install_packages(['numpy'])
        ...     result = client.execute_code('import numpy as np; print(np.pi)')
    """

    def __init__(
        self,
        region: str,
        session: Optional[boto3.Session] = None,
        integration_source: Optional[str] = None,
        boto_client_config: Optional[Config] = None,
    ) -> None:
        """Initialize a Code Interpreter client for the specified AWS region.

        Args:
            region (str): The AWS region to use.
            session (Optional[boto3.Session]): Optional boto3 session.
            integration_source (Optional[str]): Framework integration identifier
                for telemetry (e.g., 'langchain', 'crewai'). Used to track
                customer acquisition from different integrations.
            boto_client_config (Optional[Config]): Optional botocore client
                configuration for the data-plane client (e.g., custom
                ``read_timeout`` or ``retries``). By default,
                ``invoke_code_interpreter`` is only retried when throttled, to
                prevent re-executing non-idempotent commands on read timeouts
                or server errors, while session lifecycle operations keep
                default retries. Setting ``max_attempts`` or
                ``total_max_attempts`` in ``retries`` opts in to botocore
                retries for ``invoke_code_interpreter`` too, so a command may
                run more than once; setting only ``mode`` does not.
        """
        self.region = region
        self.logger = logging.getLogger(__name__)
        self.integration_source = integration_source

        if session is None:
            session = boto3.Session()

        # Build config with user-agent for telemetry
        user_agent_extra = build_user_agent_suffix(integration_source)

        # Control plane config (no special timeout)
        control_config = Config(user_agent_extra=user_agent_extra)

        # Data plane config (default read_timeout=300, overridable via boto_client_config)
        retries: Dict[str, Any] = {}
        if boto_client_config is not None:
            existing_user_agent = getattr(boto_client_config, "user_agent_extra", None)
            combined_user_agent = (
                f"{existing_user_agent} {user_agent_extra}" if existing_user_agent else user_agent_extra
            )
            data_config = (
                Config(read_timeout=300).merge(boto_client_config).merge(Config(user_agent_extra=combined_user_agent))
            )
            existing_retries = getattr(boto_client_config, "retries", None)
            if existing_retries is not None:
                # botocore writes AWS_MAX_ATTEMPTS into the retries dict it is given, so pass a copy
                # to still know below what the caller set.
                retries = existing_retries
                data_config = data_config.merge(Config(retries=dict(retries)))
        else:
            data_config = Config(read_timeout=300, user_agent_extra=user_agent_extra)

        # Control plane client — let boto3 resolve endpoint natively (includes region validation).
        # Only pass endpoint_url when an environment override is set.
        cp_kwargs: dict = {"region_name": region, "config": control_config}
        if CP_ENDPOINT_OVERRIDE:
            cp_kwargs["endpoint_url"] = CP_ENDPOINT_OVERRIDE
        self.control_plane_client = session.client("bedrock-agentcore-control", **cp_kwargs)

        # Data plane client — same pattern.
        dp_kwargs: dict = {"region_name": region, "config": data_config}
        if DP_ENDPOINT_OVERRIDE:
            dp_kwargs["endpoint_url"] = DP_ENDPOINT_OVERRIDE
        self.data_plane_client = session.client("bedrock-agentcore", **dp_kwargs)

        # Prevent botocore from retrying non-idempotent InvokeCodeInterpreter calls
        # (e.g. executeCommand) on read timeouts unless the caller explicitly set the number of attempts.
        if "max_attempts" not in retries and "total_max_attempts" not in retries:
            self.data_plane_client.meta.events.register_first(
                "needs-retry.bedrock-agentcore.InvokeCodeInterpreter",
                _disable_invoke_retry,
            )

        self._identifier = None
        self._session_id = None
        self._file_descriptions: Dict[str, str] = {}

    @property
    def identifier(self) -> Optional[str]:
        """Get the current code interpreter identifier."""
        return self._identifier

    @identifier.setter
    def identifier(self, value: Optional[str]):
        """Set the code interpreter identifier."""
        self._identifier = value

    @property
    def session_id(self) -> Optional[str]:
        """Get the current session ID."""
        return self._session_id

    @session_id.setter
    def session_id(self, value: Optional[str]):
        """Set the session ID."""
        self._session_id = value

    def create_code_interpreter(
        self,
        name: str,
        execution_role_arn: str,
        network_configuration: Optional[Dict] = None,
        description: Optional[str] = None,
        certificates: Optional[List[Union[Certificate, Dict[str, Any]]]] = None,
        tags: Optional[Dict[str, str]] = None,
        client_token: Optional[str] = None,
    ) -> Dict:
        """Create a custom code interpreter with specific configuration.

        This is a control plane operation that provisions a new code interpreter
        with custom settings including VPC configuration.

        Args:
            name (str): The name for the code interpreter.
                Must match pattern [a-zA-Z][a-zA-Z0-9_]{0,47}
            execution_role_arn (str): IAM role ARN with permissions for interpreter operations
            network_configuration (Optional[Dict]): Network configuration:
                {
                    "networkMode": "PUBLIC" or "VPC",
                    "vpcConfig": {  # Required if networkMode is VPC
                        "securityGroups": ["sg-xxx"],
                        "subnets": ["subnet-xxx"]
                    }
                }
            description (Optional[str]): Description of the interpreter (1-4096 chars)
            certificates (Optional[List[Union[Certificate, Dict]]]): Root CA certificates
                from Secrets Manager for the code interpreter to trust.
            tags (Optional[Dict[str, str]]): Tags for the interpreter
            client_token (Optional[str]): Idempotency token

        Returns:
            Dict: Response containing:
                - codeInterpreterArn (str): ARN of created interpreter
                - codeInterpreterId (str): Unique interpreter identifier
                - createdAt (datetime): Creation timestamp
                - status (str): Interpreter status (CREATING, READY, etc.)

        Example:
            >>> client = CodeInterpreter('us-west-2')
            >>> # Create interpreter with VPC
            >>> response = client.create_code_interpreter(
            ...     name="my_secure_interpreter",
            ...     execution_role_arn="arn:aws:iam::123456789012:role/InterpreterRole",
            ...     network_configuration={
            ...         "networkMode": "VPC",
            ...         "vpcConfig": {
            ...             "securityGroups": ["sg-12345"],
            ...             "subnets": ["subnet-abc123"]
            ...         }
            ...     },
            ...     description="Secure interpreter for data analysis"
            ... )
            >>> interpreter_id = response['codeInterpreterId']
        """
        self.logger.info("Creating code interpreter: %s", name)

        request_params = {
            "name": name,
            "executionRoleArn": execution_role_arn,
            "networkConfiguration": network_configuration or {"networkMode": "PUBLIC"},
        }

        if description:
            request_params["description"] = description

        if certificates:
            request_params["certificates"] = [_to_dict(c) for c in certificates]

        if tags:
            request_params["tags"] = tags

        if client_token:
            request_params["clientToken"] = client_token

        response = self.control_plane_client.create_code_interpreter(**request_params)
        return response

    def delete_code_interpreter(self, interpreter_id: str, client_token: Optional[str] = None) -> Dict:
        """Delete a custom code interpreter.

        Args:
            interpreter_id (str): The code interpreter identifier to delete
            client_token (Optional[str]): Idempotency token

        Returns:
            Dict: Response containing:
                - codeInterpreterId (str): ID of deleted interpreter
                - lastUpdatedAt (datetime): Update timestamp
                - status (str): Deletion status

        Example:
            >>> client.delete_code_interpreter("my-interpreter-abc123")
        """
        self.logger.info("Deleting code interpreter: %s", interpreter_id)

        request_params = {"codeInterpreterId": interpreter_id}
        if client_token:
            request_params["clientToken"] = client_token

        response = self.control_plane_client.delete_code_interpreter(**request_params)
        return response

    def get_code_interpreter(self, interpreter_id: str) -> Dict:
        """Get detailed information about a code interpreter.

        Args:
            interpreter_id (str): The code interpreter identifier

        Returns:
            Dict: Interpreter details including:
                - codeInterpreterArn, codeInterpreterId, name, description
                - createdAt, lastUpdatedAt
                - executionRoleArn
                - networkConfiguration
                - status (CREATING, CREATE_FAILED, READY, DELETING, etc.)
                - failureReason (if failed)

        Example:
            >>> interpreter_info = client.get_code_interpreter("my-interpreter-abc123")
            >>> print(f"Status: {interpreter_info['status']}")
        """
        self.logger.info("Getting code interpreter: %s", interpreter_id)
        response = self.control_plane_client.get_code_interpreter(codeInterpreterId=interpreter_id)
        return response

    def list_code_interpreters(
        self,
        interpreter_type: Optional[str] = None,
        max_results: int = 10,
        next_token: Optional[str] = None,
    ) -> Dict:
        """List all code interpreters in the account.

        Args:
            interpreter_type (Optional[str]): Filter by type: "SYSTEM" or "CUSTOM"
            max_results (int): Maximum results to return (1-100, default 10)
            next_token (Optional[str]): Token for pagination

        Returns:
            Dict: Response containing:
                - codeInterpreterSummaries (List[Dict]): List of interpreter summaries
                - nextToken (str): Token for next page (if more results)

        Example:
            >>> # List all custom interpreters
            >>> response = client.list_code_interpreters(interpreter_type="CUSTOM")
            >>> for interp in response['codeInterpreterSummaries']:
            ...     print(f"{interp['name']}: {interp['status']}")
        """
        self.logger.info("Listing code interpreters (type=%s)", interpreter_type)

        request_params = {"maxResults": max_results}
        if interpreter_type:
            request_params["type"] = interpreter_type
        if next_token:
            request_params["nextToken"] = next_token

        response = self.control_plane_client.list_code_interpreters(**request_params)
        return response

    def start(
        self,
        identifier: Optional[str] = DEFAULT_IDENTIFIER,
        name: Optional[str] = None,
        session_timeout_seconds: Optional[int] = DEFAULT_TIMEOUT,
    ) -> str:
        """Start a code interpreter sandbox session.

        Args:
            identifier (Optional[str]): The interpreter identifier to use.
                Can be DEFAULT_IDENTIFIER or a custom interpreter ID from create_code_interpreter.
            name (Optional[str]): A name for this session.
            session_timeout_seconds (Optional[int]): The timeout in seconds.
                Default: 900 (15 minutes).

        Returns:
            str: The session ID of the newly created session.

        Example:
            >>> # Use system interpreter
            >>> session_id = client.start()
            >>>
            >>> # Use custom interpreter with VPC
            >>> session_id = client.start(
            ...     identifier="my-interpreter-abc123",
            ...     session_timeout_seconds=1800  # 30 minutes
            ... )
        """
        self.logger.info("Starting code interpreter session...")

        response = self.data_plane_client.start_code_interpreter_session(
            codeInterpreterIdentifier=identifier,
            name=name or f"code-session-{uuid.uuid4().hex[:8]}",
            sessionTimeoutSeconds=session_timeout_seconds,
        )

        self.identifier = response["codeInterpreterIdentifier"]
        self.session_id = response["sessionId"]

        self.logger.info("✅ Session started: %s", self.session_id)
        return self.session_id

    def stop(self) -> bool:
        """Stop the current code interpreter session if one is active.

        Returns:
            bool: True if successful or no session was active.
        """
        self.logger.info("Stopping code interpreter session...")

        if not self.session_id or not self.identifier:
            return True

        self.data_plane_client.stop_code_interpreter_session(
            codeInterpreterIdentifier=self.identifier, sessionId=self.session_id
        )

        self.logger.info("✅ Session stopped: %s", self.session_id)
        self.identifier = None
        self.session_id = None
        return True

    def get_session(self, interpreter_id: Optional[str] = None, session_id: Optional[str] = None) -> Dict:
        """Get detailed information about a code interpreter session.

        Args:
            interpreter_id (Optional[str]): Interpreter ID (uses current if not provided)
            session_id (Optional[str]): Session ID (uses current if not provided)

        Returns:
            Dict: Session details including:
                - sessionId, codeInterpreterIdentifier, name
                - status (READY, TERMINATED)
                - createdAt, lastUpdatedAt
                - sessionTimeoutSeconds

        Example:
            >>> session_info = client.get_session()
            >>> print(f"Session status: {session_info['status']}")
        """
        interpreter_id = interpreter_id or self.identifier
        session_id = session_id or self.session_id

        if not interpreter_id or not session_id:
            raise ValueError("Interpreter ID and Session ID must be provided or available from current session")

        self.logger.info("Getting session: %s", session_id)

        response = self.data_plane_client.get_code_interpreter_session(
            codeInterpreterIdentifier=interpreter_id, sessionId=session_id
        )
        return response

    def list_sessions(
        self,
        interpreter_id: Optional[str] = None,
        status: Optional[str] = None,
        max_results: int = 10,
        next_token: Optional[str] = None,
    ) -> Dict:
        """List code interpreter sessions for a specific interpreter.

        Args:
            interpreter_id (Optional[str]): Interpreter ID (uses current if not provided)
            status (Optional[str]): Filter by status: "READY" or "TERMINATED"
            max_results (int): Maximum results (1-100, default 10)
            next_token (Optional[str]): Pagination token

        Returns:
            Dict: Response containing:
                - items (List[Dict]): List of session summaries
                - nextToken (str): Token for next page (if more results)

        Example:
            >>> # List all active sessions
            >>> response = client.list_sessions(status="READY")
            >>> for session in response['items']:
            ...     print(f"Session {session['sessionId']}: {session['status']}")
        """
        interpreter_id = interpreter_id or self.identifier
        if not interpreter_id:
            raise ValueError("Interpreter ID must be provided or available from current session")

        self.logger.info("Listing sessions for interpreter: %s", interpreter_id)

        request_params = {"codeInterpreterIdentifier": interpreter_id, "maxResults": max_results}
        if status:
            request_params["status"] = status
        if next_token:
            request_params["nextToken"] = next_token

        response = self.data_plane_client.list_code_interpreter_sessions(**request_params)
        return response

    def invoke(self, method: str, params: Optional[Dict] = None):
        r"""Invoke a method in the code interpreter sandbox.

        If no session is active, automatically starts a new session.

        Args:
            method (str): The name of the method to invoke.
            params (Optional[Dict]): Parameters to pass to the method.

        Returns:
            dict: The response from the code interpreter service.

        Example:
            >>> # List files in the sandbox
            >>> result = client.invoke('listFiles')
            >>>
            >>> # Execute Python code
            >>> code = "import pandas as pd\\ndf = pd.DataFrame({'a': [1,2,3]})\\nprint(df)"
            >>> result = client.invoke('execute', {'code': code})
        """
        if not self.session_id or not self.identifier:
            self.start()

        return self.data_plane_client.invoke_code_interpreter(
            codeInterpreterIdentifier=self.identifier,
            sessionId=self.session_id,
            name=method,
            arguments=params or {},
        )

    def upload_file(
        self,
        path: str,
        content: Union[str, bytes],
        description: str = "",
    ) -> Dict[str, Any]:
        r"""Upload a file to the code interpreter environment.

        This is a convenience wrapper around the writeFiles method that provides
        a cleaner interface for file uploads with optional semantic descriptions.

        Args:
            path: Relative path where the file should be saved (e.g., 'data.csv',
                'scripts/analysis.py'). Must be relative to the working directory.
                Absolute paths starting with '/' are not allowed.
            content: File content as string (text files) or bytes (binary files).
                    Binary content will be encoded automatically by botocore.
            description: Optional semantic description of the file contents.
                        This is stored as metadata and can help LLMs understand
                        the data structure (e.g., "CSV with columns: date, revenue, product_id").

        Returns:
            Dict containing the result of the write operation.

        Raises:
            ValueError: If path is absolute or content type is invalid.

        Example:
            >>> # Upload a CSV file
            >>> client.upload_file(
            ...     path='sales_data.csv',
            ...     content='date,revenue\n2024-01-01,1000\n2024-01-02,1500',
            ...     description='Daily sales data with columns: date, revenue'
            ... )

            >>> # Upload a Python script
            >>> client.upload_file(
            ...     path='scripts/analyze.py',
            ...     content='import pandas as pd\ndf = pd.read_csv("sales_data.csv")'
            ... )
        """
        if path.startswith("/"):
            raise ValueError(
                f"Path must be relative, not absolute. Got: {path}. Use paths like 'data.csv' or 'scripts/analysis.py'."
            )

        # Handle binary content
        if isinstance(content, bytes):
            file_content = {"path": path, "blob": content}
        else:
            file_content = {"path": path, "text": content}

        if description:
            self.logger.info("Uploading file: %s (%s)", path, description)
        else:
            self.logger.info("Uploading file: %s", path)

        result = self.invoke("writeFiles", {"content": [file_content]})

        # Store description as metadata (available for future LLM context)
        if description:
            self._file_descriptions[path] = description

        return result

    def upload_files(
        self,
        files: List[Dict[str, str]],
    ) -> Dict[str, Any]:
        """Upload multiple files to the code interpreter environment.

        This operation is atomic - either all files are written or none are.
        If any file fails, the entire operation fails.

        Args:
            files: List of file specifications, each containing:
                - 'path': Relative file path
                - 'content': File content (string or bytes)
                - 'description': Optional semantic description

        Returns:
            Dict containing the result of the write operation.

        Example:
            >>> client.upload_files([
            ...     {'path': 'data.csv', 'content': csv_data, 'description': 'Sales data'},
            ...     {'path': 'config.json', 'content': json_config}
            ... ])
        """
        file_contents = []
        for file_spec in files:
            path = file_spec["path"]
            content = file_spec["content"]

            if path.startswith("/"):
                raise ValueError(f"Path must be relative, not absolute. Got: {path}")

            if isinstance(content, bytes):
                file_contents.append({"path": path, "blob": content})
            else:
                file_contents.append({"path": path, "text": content})

        self.logger.info("Uploading %d files", len(files))
        return self.invoke("writeFiles", {"content": file_contents})

    def install_packages(
        self,
        packages: List[str],
        upgrade: bool = False,
    ) -> Dict[str, Any]:
        """Install Python packages in the code interpreter environment.

        This is a convenience wrapper around executeCommand that handles
        pip install commands with proper formatting.

        Args:
            packages: List of package names to install. Can include version
                    specifiers (e.g., ['pandas>=2.0', 'numpy', 'scikit-learn==1.3.0']).
            upgrade: If True, adds --upgrade flag to update existing packages.

        Returns:
            Dict containing the command execution result with stdout/stderr.

        Example:
            >>> # Install multiple packages
            >>> client.install_packages(['pandas', 'matplotlib', 'scikit-learn'])

            >>> # Install with version constraints
            >>> client.install_packages(['pandas>=2.0', 'numpy<2.0'])

            >>> # Upgrade existing packages
            >>> client.install_packages(['pandas'], upgrade=True)
        """
        if not packages:
            raise ValueError("At least one package name must be provided")

        # Validate package names against allowlist pattern
        for pkg in packages:
            if not VALID_PACKAGE_NAME.match(pkg):
                raise ValueError(f"Invalid package name: {pkg}")

        # Quote each argument so it is passed to the command as a single literal token.
        packages_str = " ".join(shlex.quote(pkg) for pkg in packages)
        upgrade_flag = "--upgrade " if upgrade else ""
        command = f"pip install {upgrade_flag}{packages_str}"

        self.logger.info("Installing packages: %s", packages_str)
        return self.invoke("executeCommand", {"command": command})

    def download_file(
        self,
        path: str,
    ) -> Union[str, bytes]:
        """Download/read a file from the code interpreter environment.

        Args:
            path: Path to the file to read.

        Returns:
            File content as string, or bytes if the file contains binary content
            (images, PDFs, etc.).

        Raises:
            FileNotFoundError: If the file doesn't exist.

        Example:
            >>> # Read a generated file
            >>> content = client.download_file('output/results.csv')
            >>> print(content)
        """
        self.logger.info("Downloading file: %s", path)
        result = self.invoke("readFiles", {"paths": [path]})

        # Parse the response to extract file content
        # Response structure from the API
        if "stream" in result:
            for event in result["stream"]:
                if "result" in event:
                    for content_item in event["result"].get("content", []):
                        if content_item.get("type") == "resource":
                            resource = content_item.get("resource", {})
                            if "text" in resource:
                                return resource["text"]
                            elif "blob" in resource:
                                raw = resource["blob"]
                                try:
                                    return raw.decode("utf-8")
                                except (UnicodeDecodeError, ValueError):
                                    return raw

        raise FileNotFoundError(f"Could not read file: {path}")

    def download_files(
        self,
        paths: List[str],
    ) -> Dict[str, Union[str, bytes]]:
        """Download/read multiple files from the code interpreter environment.

        Args:
            paths: List of file paths to read.

        Returns:
            Dict mapping file paths to their contents. Values are strings for
            text files, or bytes for binary files (images, PDFs, etc.).

        Example:
            >>> files = client.download_files(['data.csv', 'results.json'])
            >>> print(files['data.csv'])
        """
        self.logger.info("Downloading %d files", len(paths))
        result = self.invoke("readFiles", {"paths": paths})

        files = {}
        if "stream" in result:
            for event in result["stream"]:
                if "result" in event:
                    for content_item in event["result"].get("content", []):
                        if content_item.get("type") == "resource":
                            resource = content_item.get("resource", {})
                            uri = resource.get("uri", "")
                            file_path = uri.replace("file://", "")

                            if "text" in resource:
                                files[file_path] = resource["text"]
                            elif "blob" in resource:
                                raw = resource["blob"]
                                try:
                                    files[file_path] = raw.decode("utf-8")
                                except (UnicodeDecodeError, ValueError):
                                    files[file_path] = raw

        return files

    def execute_code(
        self,
        code: str,
        language: str = "python",
        clear_context: bool = False,
    ) -> Dict[str, Any]:
        """Execute code in the interpreter environment.

        This is a convenience wrapper around the executeCode method with
        typed parameters for better IDE support and validation.

        Args:
            code: The code to execute.
            language: Programming language - 'python', 'javascript', or 'typescript'.
                    Default is 'python'.
            clear_context: If True, clears all previous variable state before execution.
                        Default is False (variables persist across calls).
                        Note: Only supported for Python. Ignored for JavaScript/TypeScript.

        Returns:
            Dict containing execution results including stdout, stderr, exit_code.

        Example:
            >>> # Execute Python code
            >>> result = client.execute_code('''
            ... import pandas as pd
            ... df = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
            ... print(df.describe())
            ... ''')

            >>> # Clear context and start fresh
            >>> result = client.execute_code('x = 10', clear_context=True)
        """
        valid_languages = ["python", "javascript", "typescript"]
        if language not in valid_languages:
            raise ValueError(f"Language must be one of {valid_languages}, got: {language}")

        self.logger.info("Executing %s code (%d chars)", language, len(code))

        return self.invoke(
            "executeCode",
            {
                "code": code,
                "language": language,
                "clearContext": clear_context,
            },
        )

    def execute_command(
        self,
        command: str,
    ) -> Dict[str, Any]:
        """Execute a shell command in the interpreter environment.

        This is a convenience wrapper around executeCommand.

        Args:
            command: Shell command to execute.

        Returns:
            Dict containing command execution results.

        Example:
            >>> # List files
            >>> result = client.execute_command('ls -la')

            >>> # Check Python version
            >>> result = client.execute_command('python --version')
        """
        self.logger.info("Executing shell command: %s...", command[:50])
        return self.invoke("executeCommand", {"command": command})

    def clear_context(self) -> Dict[str, Any]:
        """Clear all variable state in the Python execution context.

        This resets the interpreter to a fresh state, removing all
        previously defined variables, imports, and function definitions.

        Note: Only affects Python context. JavaScript/TypeScript contexts
        are not affected.

        Returns:
            Dict containing the result of the clear operation.

        Example:
            >>> client.execute_code('x = 10')
            >>> client.execute_code('print(x)')  # prints 10
            >>> client.clear_context()
            >>> client.execute_code('print(x)')  # NameError: x is not defined
        """
        self.logger.info("Clearing Python execution context")
        return self.invoke(
            "executeCode",
            {
                "code": "# Context cleared",
                "language": "python",
                "clearContext": True,
            },
        )


@contextmanager
def code_session(
    region: str,
    session: Optional[boto3.Session] = None,
    identifier: Optional[str] = None,
    boto_client_config: Optional[Config] = None,
) -> Generator[CodeInterpreter, None, None]:
    """Context manager for creating and managing a code interpreter session.

    Args:
        region (str): AWS region.
        session (Optional[boto3.Session]): Optional boto3 session.
        identifier (Optional[str]): Interpreter identifier (system or custom).
        boto_client_config (Optional[Config]): Optional botocore client
            configuration for the data-plane client.

    Yields:
        CodeInterpreter: An initialized and started code interpreter client.

    Example:
        >>> # Use system interpreter
        >>> with code_session('us-west-2') as client:
        ...     result = client.invoke('listFiles')
        ...
        >>> # Use custom VPC interpreter
        >>> with code_session('us-west-2', identifier='my-secure-interpreter') as client:
        ...     # Secure data analysis
        ...     pass
    """
    client_kwargs: Dict[str, Any] = {"session": session}
    if boto_client_config is not None:
        client_kwargs["boto_client_config"] = boto_client_config
    client = CodeInterpreter(region, **client_kwargs)
    if identifier is not None:
        client.start(identifier=identifier)
    else:
        client.start()

    try:
        yield client
    finally:
        client.stop()
