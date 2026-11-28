"""CH09 snapshot = final version
Changes from CH08:
  - ExecutionContext transfer_to, transfer_tools fields added
This file is identical to the final version of src.context.
"""

# CH09 context is identical to the final version, direct re-export
from src.context import (  # noqa: F401
    ExecutionContext,
    AgentResult,
    PendingToolCall,
    ToolConfirmation,
)
