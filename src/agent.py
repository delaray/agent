# *****************************************************************************
# Core Agent class for the agent framework.
# *****************************************************************************

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Type

from pydantic import BaseModel

from src.context import (
    AgentResult,
    ExecutionContext,
    PendingToolCall,
    ToolConfirmation,
)
from src.llm import LlmClient, LlmRequest, LlmResponse
from src.tools.base import BaseTool, FunctionTool
from src.tools.helpers import format_tool_definition
from src.types import (
    Event,
    Message,
    ToolCall,
    ToolResult,
)

if TYPE_CHECKING:
    from src.memory.long_term import TaskMemoryManager
    from src.memory.session import BaseSessionManager

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# RUN: Run Agent Loop for the agent framework
# -----------------------------------------------------------------------------

async def _run(
    agent: Agent,
    user_input: str | None = None,
    context: ExecutionContext | None = None,
    session_id: str | None = None,
    tool_confirmations: list[ToolConfirmation] | None = None,
    verbose: bool = False,
     ) -> AgentResult | None:
    """Execute the agent."""

    # Load or create session
    session = None
    if session_id and agent.session_manager:
        session = await agent.session_manager.get_or_create(session_id)

        # Create or reuse context
        if context is None:
            context = ExecutionContext(
                session=session,
                session_manager=agent.session_manager,
                memory_manager=agent.memory_manager,
            )
            # Restore previous events from session
            if session:
                context.events = list(session.events)
                context.state = dict(session.state)
        elif context.memory_manager is None:
            context.memory_manager = agent.memory_manager

        # Handle tool confirmations (human-in-the-loop resume)
        if tool_confirmations:
            await agent._process_confirmations(context, tool_confirmations)

        # Add user input as the first event
        if user_input:
            user_event = Event(
                execution_id=context.execution_id,
                author="user",
                content=[Message(role="user", content=user_input)],
            )
            context.add_event(user_event)

        # Set up code execution environment if needed
        if agent.code_execution == "e2b" and context.code_env is None:
            await agent._setup_code_env(context)

        try:
            # Execute steps until completion or max steps reached
            while not context.final_result and context.current_step < agent.max_steps:
                result = await agent.step(context, verbose=verbose)

                # Check for pending tool calls (human-in-the-loop)
                if result and result.status == "pending_confirmation":
                    if session and agent.session_manager:
                        session.events = list(context.events)
                        session.state = dict(context.state)
                        await agent.session_manager.save(session)
                    return result

                # Check if the last event is a final response
                if context.events:
                    Last_Event = context.events[-1]
                    if agent._is_final_response(last_event):
                        context.final_result = agent._extract_final_result(last_event)

                # Check for agent transfer
                if context.transfer_to:
                    target_name = context.transfer_to
                    context.transfer_to = None
                    target = agent._find_agent(target_name)
                    if target:
                        return await target.run(context=context,
                                                verbose=verbose)

            # Save memory if manager is available
            if agent.memory_manager:
                try:
                    await agent.memory_manager.save(context)
                except Exception as e:
                    logger.warning(f"Failed to save memory: {e}")

            # Save session (sync events back)
            if session and agent.session_manager:
                session.events = list(context.events)
                session.state = dict(context.state)
                await agent.session_manager.save(session)

            return AgentResult(output=context.final_result, context=context)
        finally:
            if context.code_env is not None:
                context.code_env.kill()


# -----------------------------------------------------------------------------
# STEP: # Execute one step of the agent loop
# -----------------------------------------------------------------------------

async def _step(agent: Agent, context: ExecutionContext, verbose: bool = False,
                ) -> AgentResult | None:
    """Perform one think-act cycle."""


    # Prepare what to send to the LLM
    llm_request = await agent._prepare_llm_request(context)

    # Run before-LLM callbacks
    for callback in agent.before_llm_callbacks:
        cb_result = callback(context, llm_request)
        if hasattr(cb_result, "__await__"):
            cb_result = await cb_result
        if isinstance(cb_result, LlmResponse):
            # Callback provided a response, skip LLM call
            llm_response = cb_result
            break
    else:
        # Get LLM's decision
        llm_response = await agent.think(llm_request)

    if verbose:
        agent._log_response(llm_response)

    # Record LLM response as an event
    response_event = Event(
        execution_id=context.execution_id,
        author=agent.name,
        content=llm_response.content,
    )
    context.add_event(response_event)

    # Execute tools if the LLM requested any
    tool_calls = [c for c in llm_response.content if isinstance(c, ToolCall)]
    if tool_calls:
        result = await agent.act(context, tool_calls)
        if result and result.status == "pending_confirmation":
            return result

    context.increment_step()
    return None


# -----------------------------------------------------------------------------
# THINK:
# -----------------------------------------------------------------------------

async def _think(agent: Agent, llm_request: LlmRequest) -> LlmResponse:
    """Call the LLM to decide the next action."""
    return await agent.model.generate(llm_request)


# -----------------------------------------------------------------------------
# ACT:
# -----------------------------------------------------------------------------

async def _act(agent: Agent, context: ExecutionContext, tool_calls: List[ToolCall],
               verbose: bool = False
               ) -> AgentResult | None:
    """Execute the tools requested by the LLM."""
    tools_dict = {t.name: t for t in agent.tools}
    results = []
    pending = []

    for tool_call in tool_calls:
        if tool_call.name not in tools_dict:
            results.append(ToolResult(
                tool_call_id=tool_call.tool_call_id,
                name=tool_call.name,
                status="error",
                content=[f"Tool '{tool_call.name}' not found"],
            ))
            continue

        tool_obj = tools_dict[tool_call.name]

        # Check if tool requires confirmation (human-in-the-loop)
        if tool_obj.requires_confirmation:
            msg = tool_obj.get_confirmation_message(tool_call.arguments)
            pending.append(PendingToolCall(
                tool_call=tool_call,
                confirmation_message=msg,
            ))
            continue

        # Run before-tool callbacks
        skip = False
        for cb in agent.before_tool_callbacks:
            cb_result = cb(context, tool_call)
            if hasattr(cb_result, "__await__"):
                cb_result = await cb_result
            if cb_result is not None:
                # Callback returned a replacement result
                results.append(ToolResult(
                    tool_call_id=tool_call.tool_call_id,
                    name=tool_call.name,
                    status="success",
                    content=[cb_result],
                ))
                skip = True
                break

        if skip:
            continue

        # Execute the tool
        try:
            output = await tool_obj(context, **tool_call.arguments)
            tool_result = ToolResult(
                tool_call_id=tool_call.tool_call_id,
                name=tool_call.name,
                status="success",
                content=[output],
            )
        except Exception as e:
            tool_result = ToolResult(
                tool_call_id=tool_call.tool_call_id,
                name=tool_call.name,
                status="error",
                content=[str(e)],
            )

        # Run after-tool callbacks
        for cb in agent.after_tool_callbacks:
            cb_result = cb(context, tool_result)
            if hasattr(cb_result, "__await__"):
                cb_result = await cb_result
            if cb_result is not None:
                tool_result = cb_result

        results.append(tool_result)

    # If there are pending confirmations, pause execution
    if pending:
        # Store pending calls in context state
        context.state["pending_tool_calls"] = [
            p.model_dump() for p in pending
        ]
        # Still record any results we have
        if results:
            tool_event = Event(
                execution_id=context.execution_id,
                author=agent.name,
                content=results,
            )
            context.add_event(tool_event)
        return AgentResult(
            output=None,
            context=context,
            status="pending_confirmation",
            pending_tool_calls=pending,
        )

    # Record tool results
    if results:
        tool_event = Event(
            execution_id=context.execution_id,
            author=agent.name,
            content=results,
        )
        context.add_event(tool_event)

    # Handle transfer_to (CH09)
    for result in results:
        if result.name == "transfer_to_agent" and result.status == "success":
            # The transfer tool sets context.transfer_to
            pass

    return None


# -----------------------------------------------------------------------------
# PREPARE LLM REQUEST
# -----------------------------------------------------------------------------

async def prepare_llm_request(agent: Agent, context: ExecutionContext
                              ) -> LlmRequest:
    """Build an LlmRequest from the current context."""

    flat_contents = []
    for event in context.events:
        flat_contents.extend(event.content)

    # Build instructions
    instructions = []
    if agent.instructions:
        instructions.append(agent.instructions)

    # Add sandbox tools prompt (CH08)
    sandbox_prompt = agent._get_sandbox_tools_prompt()
    if sandbox_prompt:
        instructions.append(sandbox_prompt)

    # Add skills prompt if available (CH08)
    if agent.skills_path:
        try:
            from src.skills import discover_skills, generate_skills_prompt
            skills = discover_skills(agent.skills_path)
            skills_prompt = generate_skills_prompt(skills)
            if skills_prompt:
                instructions.append(skills_prompt)
        except Exception:
            pass

    # Filter tools that should be exposed to the LLM (Listing 6.38)
    llm_tools = [t for t in agent.tools if t.tool_definition is not None]

    # Determine tool choice strategy
    if agent.output_tool_name:
        tool_choice = "required"
    elif llm_tools:
        tool_choice = "auto"
    else:
        tool_choice = None

    request = LlmRequest(
        model_id=agent.model.model,
        instructions=instructions,
        contents=flat_contents,
        tools=llm_tools,
        tool_choice=tool_choice,
    )

    # Let tools modify the request (Listing 6.38)
    for tool_obj in agent.tools:
        await tool_obj.process_llm_request(context, request)

    return request


# -----------------------------------------------------------------------------
# SETUP TOOLS
# -----------------------------------------------------------------------------

def setup_tools(agent: Agent, tools: List[BaseTool]) -> List[BaseTool]:
    """
    Prepare the tools list, including dynamic tools.
    """

    tools = [t if isinstance(t, BaseTool) else FunctionTool(t)
             for t in tools]

    # Add structured output tool (CH04)
    if agent.output_type is not None:
        output_schema = agent.output_type.model_json_schema()
        output_schema.pop("title", None)
        output_schema.pop("$defs", None)

        tool_definition = format_tool_definition(
            "final_answer",
            "Return the final structured answer matching the required schema.",
            {
                "type": "object",
                "properties": {"output": output_schema},
                "required": ["output"],
            },
        )

        captured_type = agent.output_type

        def _parse_output(output: Any) -> Any:
            if isinstance(output, dict):
                return captured_type.model_validate(output)
            return output

        final_answer_tool = FunctionTool(
            func=_parse_output,
            name="final_answer",
            description="Return the final structured answer.",
            tool_definition=tool_definition,
        )
        tools.append(final_answer_tool)
        agent.output_tool_name = "final_answer"

    # Collect sandbox-executable tools (CH08)
    invalid_sandbox_tools = []
    for t in tools:
        if not isinstance(t, FunctionTool) or not t.sandbox_executable:
            continue
        if agent.code_execution != "e2b":
            invalid_sandbox_tools.append(t.name)
            continue
        agent._sandbox_tools.append(t)

    if invalid_sandbox_tools:
        raise ValueError(
            f"Tools {invalid_sandbox_tools} are marked as sandbox_executable "
            "but code_execution is not enabled."
        )

    # Add code execution tool (CH08)
    if agent.code_execution == "e2b":
        from src.tools.code_execution import execute_python
        assert isinstance(execute_python, FunctionTool)
        tools.append(execute_python)

    # Add transfer tool (CH09)
    if agent.sub_agents:
        from src.transfer import create_transfer_tool
        transfer_tool = create_transfer_tool(agent.sub_agents)
        tools.append(transfer_tool)

    # Add memory tool if memory_manager is available (CH06)
    if agent.memory_manager:
        from src.tools.memory_tool import MemoryTool
        tools.append(MemoryTool())

    return tools


# -----------------------------------------------------------------------------
# IS_FINAL_RESPONSE
# -----------------------------------------------------------------------------

def is_final_response(agent: Agent, event: Event) -> bool:
    """
    Check if this event contains a final response.
    """

    if agent.output_tool_name:
        for item in event.content:
            if (
                isinstance(item, ToolResult)
                and item.name == agent.output_tool_name
                and item.status == "success"
            ):
                return True
        return False

    has_tool_calls = any(isinstance(c, ToolCall) for c in event.content)
    has_tool_results = any(isinstance(c, ToolResult) for c in event.content)

    return not has_tool_calls and not has_tool_results


# -----------------------------------------------------------------------------
# EXTRACT_FINAL_RESULT
# -----------------------------------------------------------------------------

def extract_final_result(agent: Agent, event: Event) -> Any:
    """
    Extract the final result from an event.
    """

    # Check if the agent has a designated output tool and if the event
    # contains a successful result from that tool.
    if agent.output_tool_name:
        for item in event.content:
            if (
                isinstance(item, ToolResult)
                and item.name == agent.output_tool_name
                and item.status == "success"
                and item.content
            ):
                return item.content[0]

    # Check if agent has provided a final message from the assistant
    for item in event.content:
        if isinstance(item, Message) and item.role == "assistant":
            return item.content

    return None


# -----------------------------------------------------------------------------
# SETUP_CODE_ENV
# -----------------------------------------------------------------------------

async def setup_code_env(agent: Agent, context: ExecutionContext):
    """
    Set up E2B sandbox environment (CH08).
    """
    try:
        from e2b_code_interpreter import Sandbox
        sandbox = Sandbox.create(timeout=300)
        context.code_env = sandbox

        # Upload sandbox-executable tools
        agent._register_sandbox_tools(sandbox)

        # Upload skills if available
        if agent.skills_path:
            from src.skills import discover_skills
            skills = discover_skills(agent.skills_path)
            for skill_info in skills:
                skill_name = skill_info.name
                sandbox.files.write(
                    f"/home/user/skills/{skill_name}/{skill_info.path.name}",
                    skill_info.path.read_text(),
                )
    except Exception as e:
        logger.warning(f"Failed to set up code execution environment: {e}")


# *****************************************************************************
# Part 2: Agent class and related components
# *****************************************************************************

# -----------------------------------------------------------------------------
# Agent class definition and initialization
# -----------------------------------------------------------------------------

class Agent:
    """
    Tool-calling agent with ReAct loop.
    Supports structured output, callbacks, sessions, memory,
    code execution, skills, and multi-agent patterns.
    """

    def __init__(
        self,
        model: LlmClient,
        tools: List[BaseTool] | None = None,
        instructions: str = "",
        max_steps: int = 10,
        name: str = "agent",
        description: str = "",
        # CH04 structured output
        output_type: Optional[Type[BaseModel]] = None,
        # CH05 callbacks
        before_tool_callbacks: list[Callable] | None = None,
        after_tool_callbacks: list[Callable] | None = None,
        # CH06 session & memory
        session_manager: Optional["BaseSessionManager"] = None,
        memory_manager: Optional["TaskMemoryManager"] = None,
        before_llm_callbacks: list[Callable] | None = None,
        # CH08 code execution
        code_execution: str | None = None,  # "e2b"
        skills_path: str | None = None,
        # CH09 multi-agent
        sub_agents: list["Agent"] | None = None,
        disallow_transfer_to_peers: bool = False,
         ):

        self.model = model
        self.instructions = instructions
        self.max_steps = max_steps
        self.name = name
        self.description = description
        self.output_type = output_type
        self.output_tool_name: str | None = None
        self.before_tool_callbacks = before_tool_callbacks or []
        self.after_tool_callbacks = after_tool_callbacks or []
        self.before_llm_callbacks = before_llm_callbacks or []
        self.session_manager = session_manager
        self.memory_manager = memory_manager
        self.code_execution = code_execution
        self.skills_path = skills_path
        self.sub_agents = sub_agents or []
        self.disallow_transfer_to_peers = disallow_transfer_to_peers
        self.parent: Agent | None = None
        self._sandbox_tools: List[FunctionTool] = []
        self.tools = self._setup_tools(tools or [])

        # Set up sub-agent relationships
        if self.sub_agents:
            self._validate_and_set_sub_agents()

    # ------------------------------------------------------------------ #
    # Core loop: Run, Step, Think, Act
    # ------------------------------------------------------------------ #

    # Run the main agent loop
    async def run(
        self,
        user_input: str | None = None,
        context: ExecutionContext | None = None,
        session_id: str | None = None,
        tool_confirmations: list[ToolConfirmation] | None = None,
        verbose: bool = False,
         ) -> AgentResult | None:
        """
        Execute the agent.
        """

        return await _run(self, user_input=user_input, context=context,
                          session_id=session_id,
                          tool_confirmations=tool_confirmations,
                          verbose=verbose,
                          )

    # Execute one step of the agent loop
    async def step(
        self,
        context: ExecutionContext,
        verbose: bool = False,
    ) -> AgentResult | None:
        """Perform one think-act cycle."""

        return await _step(self, context, verbose=verbose)

    # Execute THINK step of the agent loop
    async def think(self, llm_request: LlmRequest) -> LlmResponse:
        """Call the LLM to decide the next action."""

        return await _think(self, llm_request)

    # Execute ACT step of the agent loop
    async def act(self, context: ExecutionContext,  tool_calls: List[ToolCall],
                  verbose: bool = False) -> AgentResult | None:
        """Execute the tools requested by the LLM."""

        return await _act(self, context, tool_calls, verbose=verbose)

    # ------------------------------------------------------------------ #
    # Sandbox, Confirmation, Sub-agent, and other methods
    # ------------------------------------------------------------------ #

    async def _prepare_llm_request(self, context: ExecutionContext
                                   ) -> LlmRequest:
        """
        Build an LlmRequest from the current context."""
        # Flatten events into content items

        return await prepare_llm_request(self, context)

    def _is_final_response(self, event: Event) -> bool:
        """
        Check if this event contains a final response.
        """

        return is_final_response(self, event)

    def _extract_final_result(self, event: Event) -> Any:
        """
        Extract the final result from an event.
        """

        return extract_final_result(self, event)

    def _setup_tools(self, tools: List[BaseTool]) -> List[BaseTool]:
        """Prepare the tools list, including dynamic tools."""

        return setup_tools(self, tools)

    async def _setup_code_env(self, context: ExecutionContext):
        """
        Set up E2B sandbox environment (CH08).
        """

        return setup_code_env(self, context)

    def _register_sandbox_tools(self, sandbox) -> None:
        """
        Register sandbox-executable tools by running their source in
        the sandbox (CH08)."""
        tool_sources = []
        for t in self._sandbox_tools:
            source = t.get_source_code()
            tool_sources.append(source)
        combined_source = "\n\n".join(tool_sources)
        result = sandbox.run_code(combined_source)
        if result.error:
            raise RuntimeError(f"Failed to register sandbox tools: {result.error}")

    def _get_sandbox_tools_prompt(self) -> str:
        """
        Generate prompt describing sandbox-executable tools (CH08).
        """
        if not self._sandbox_tools:
            return ""
        tool_definitions = [t.tool_definition for t in self._sandbox_tools]
        tools_json = json.dumps(tool_definitions, indent=2, ensure_ascii=False)
        return (
            "\n\n## Sandbox-Executable Tools\n"
            "The following functions are pre-registered in the sandbox "
            "and can be called directly in your Python code:\n"
            f"{tools_json}"
        )

    # CH09 multi-agent helpers
    def _get_transfer_targets(self) -> list["Agent"]:
        """
        List of targets the current agent can transfer to (Listing 9.12).
        """
        targets: list["Agent"] = []

        # 1. Children
        targets.extend(self.sub_agents)

        # 2. Parent and siblings
        if self.parent:
            targets.append(self.parent)

            # 3. Siblings (optional)
            if not self.disallow_transfer_to_peers:
                for sibling in self.parent.sub_agents:
                    if sibling.name != self.name:
                        targets.append(sibling)
        return targets

    def _find_agent(self, name: str) -> Agent | None:
        """
        Search by name across the entire agent tree (Listing 9.13).
        """
        root = self
        # Go up to root of the agent tree
        while root.parent:
            root = root.parent
        # Search in the subtree starting from the root
        return root._find_in_subtree(name)

    def _find_in_subtree(self, name: str) -> Agent | None:
        """
        Search in current agent and subtree (Listing 9.13).
        """
        if self.name == name:
            return self
        for sub in self.sub_agents:
            if found := sub._find_in_subtree(name):
                return found
        return None

    def _validate_and_set_sub_agents(self) -> None:
        """
        Validate name/parent duplicates in sub_agents and set parent
        (Listing 9.11).
        """
        seen_names = set()
        for sub in self.sub_agents:
            if sub.name in seen_names:
                raise ValueError(f"Duplicate sub-agent name: '{sub.name}'")
            seen_names.add(sub.name)

            if sub.parent is not None:
                raise ValueError(
                    f"Agent '{sub.name}' already has parent '{sub.parent.name}'"
                )
            sub.parent = self

    async def _process_confirmations(self, context: ExecutionContext,
                                     confirmations: list[ToolConfirmation],
                                    ):
        """Process tool confirmations from human-in-the-loop (CH06)."""

        raw_pending = context.state.pop("pending_tool_calls", [])
        pending = [PendingToolCall.model_validate(d) for d in raw_pending]

        tools_dict = {t.name: t for t in self.tools}
        results = []

        for pending_call in pending:
            tc = pending_call.tool_call
            # Find matching confirmation
            confirmation = next(
                (c for c in confirmations if c.tool_call_id == tc.tool_call_id),
                None,
            )

            if confirmation and confirmation.approved:
                args = confirmation.modified_arguments or tc.arguments
                tool_obj = tools_dict.get(tc.name)
                if tool_obj:
                    try:
                        output = await tool_obj(context, **args)
                        results.append(ToolResult(
                            tool_call_id=tc.tool_call_id,
                            name=tc.name,
                            status="success",
                            content=[output],
                        ))
                    except Exception as e:
                        results.append(ToolResult(
                            tool_call_id=tc.tool_call_id,
                            name=tc.name,
                            status="error",
                            content=[str(e)],
                        ))
            else:
                results.append(ToolResult(
                    tool_call_id=tc.tool_call_id,
                    name=tc.name,
                    status="error",
                    content=["User denied the tool execution."],
                ))

        if results:
            tool_event = Event(
                execution_id=context.execution_id,
                author=self.name,
                content=results,
            )
            context.add_event(tool_event)

    def _log_response(self, response: LlmResponse):
        """
        Log LLM response for verbose mode.
        """
        for item in response.content:
            if isinstance(item, Message):
                logger.info(f"[{self.name}] {item.content}")
            elif isinstance(item, ToolCall):
                logger.info(f"[{self.name}] Tool call: {item.name}({item.arguments})")


# *****************************************************************************
# End of File
# *****************************************************************************
