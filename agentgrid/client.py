import asyncio
import os
import sys
import threading
from contextlib import AsyncExitStack
from typing import Optional

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class BackgroundLoop:
    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.started = threading.Event()
        self.thread = threading.Thread(
            target=self._run_loop,
            daemon=True
        )
        self.thread.start()
        self.started.wait()

    def _run_loop(self):
        asyncio.set_event_loop(self.loop)
        self.started.set()
        self.loop.run_forever()

    def run(self, coro):
        if self.loop.is_closed():
            if hasattr(coro, "close"):
                coro.close()
            raise RuntimeError("Background event loop is closed")
        if threading.current_thread() is self.thread:
            if hasattr(coro, "close"):
                coro.close()
            raise RuntimeError("Cannot synchronously run a coroutine on the background loop thread")
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        return future.result()

    async def _shutdown_loop(self):
        current_task = asyncio.current_task()
        pending = [
            task
            for task in asyncio.all_tasks(self.loop)
            if task is not current_task and not task.done()
        ]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await self.loop.shutdown_asyncgens()

    def close(self):
        if self.loop.is_closed():
            return
        if threading.current_thread() is self.thread:
            raise RuntimeError("Cannot close the background loop from its own thread")
        try:
            self.run(self._shutdown_loop())
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join()
            self.loop.close()


class MCPClient:
    def __init__(self, mode: Optional[str] = None, orch_kit: Optional[object] = None, path: Optional[str] = None):
        self.mode = mode
        self.path = path

        # In-process data configurations
        self.orch = orch_kit
        self.tools = {}
        self.resources = {}
        self.prompts = {}

        # 🌟 FIX 1: Add a components array required by agent_orch.pull_from_server()
        self.components = [] 

        # Stdio configurations
        self.session = None
        self.exit_stack = AsyncExitStack()
        self.bg = None

    def connect(self):
        if self.mode == "local":
            self.connect_local()
        elif self.mode == "stdio":
            if not hasattr(self, 'transport'):
                raise RuntimeError("Stdio transport not initialized. Call connect_to_server() first.")
            pass
        else:
            raise ValueError("Invalid mode. Choose 'local' or 'stdio'.")

    def connect_local(self):
        """Connect to an in-memory MCP server"""
        self.tools = {t.name: t for t in self.orch.tools_list}
        self.resources = {r.name: r for r in self.orch.resources_list}
        self.prompts = {p.name: p for p in self.orch.prompts_list}
        self.components = self.orch.tools_list  # Mirror tools to components
        print("\nConnected (LOCAL) with tools:", list(self.tools.keys()))

    async def _async_connect(self, path):
        is_python = path.endswith(".py")
        is_js = path.endswith(".js")

        if not (is_python or is_js):
            raise ValueError("Server script must be a .py or .js file")

        command = sys.executable if is_python else "node"

        server_params = StdioServerParameters(
            command=command,
            args=[path, "stdio"],
            env=os.environ.copy()
        )

        self.transport = stdio_client(server_params)
        self.stdio, self.write = await self.exit_stack.enter_async_context(
            self.transport
        )

        self.session = ClientSession(self.stdio, self.write)
        await self.exit_stack.enter_async_context(self.session)
        await self.session.initialize()

        # 🌟 FIX 2: Correctly pull and cache tools during connection initialization
        response = await self.session.list_tools()
        
        # Populate components and tools maps dynamically so the framework can discover them
        self.components = response.tools
        self.tools = {t.name: t for t in response.tools}

        print(f"\nConnected (STDIO) with {len(self.components)} tools discovered.")
        return self 

    def connect_to_server(self, path):
        if self.bg is not None:
            raise RuntimeError("Stdio transport is already initialized")
        self.path = path
        self.bg = BackgroundLoop()
        try:
            return self.bg.run(self._async_connect(path))
        except Exception:
            try:
                self.bg.run(self.exit_stack.aclose())
            finally:
                self.bg.close()
                self.bg = None
                self.exit_stack = AsyncExitStack()
            raise

    def _run_stdio(self, coro):
        if self.bg is None:
            raise RuntimeError("Stdio transport is not initialized")
        return self.bg.run(coro)

    # =========================
    # 🔹 Tool Calls
    # =========================
    def call_tool(self, name: str, arguments: dict):
        if self.mode == "local":
            if name not in self.tools:
                raise ValueError(f"Tool {name} not found")
            return self.tools[name].execute(**arguments)

        elif self.mode == "stdio":
            # Safely executed on background loop thread
            return self._run_stdio(self.session.call_tool(name, arguments))
        else:
            raise RuntimeError("Client not connected")

    # =========================
    # 🔹 Resource Access
    # =========================
    def get_resource(self, name: str, arguments: dict = {}):
        if self.mode == "local":
            if name not in self.resources:
                raise ValueError(f"Resource {name} not found")
            return self.resources[name].load(**arguments)

        elif self.mode == "stdio":
            # 🌟 FIX 3: Route through background thread runner to prevent blocking/runtime crash
            return self._run_stdio(self.session.get_resource(name, arguments))
        else:
            raise RuntimeError("Client not connected")

    # =========================
    # 🔹 Prompt Building
    # =========================
    def build_prompt(self, name: str, arguments: dict = {}):
        # 🌟 REMOVED 'async' from the definition to keep consistency with sync interface design
        if self.mode == "local":
            if name not in self.prompts:
                raise ValueError(f"Prompt {name} not found")
            return self.prompts[name].build(**arguments)

        elif self.mode == "stdio":
            # 🌟 FIX 4: Route through background loop thread runner
            return self._run_stdio(self.session.get_prompt(name, arguments))
        else:
            raise RuntimeError("Client not connected")

    # =========================
    # 🔹 Optional: Tool Listing
    # =========================
    def list_tools(self):
        # 🌟 REMOVED 'async' from definition so it safely defaults to sync orchestration patterns
        if self.mode == "local":
            return list(self.tools.keys())

        elif self.mode == "stdio":
            response = self._run_stdio(self.session.list_tools())
            return [tool.name for tool in response.tools]
        else:
            raise RuntimeError("Client not connected")

    # =========================
    # 🔹 Close
    # =========================
    def close(self):
        if self.bg is None:
            return
        try:
            return self.bg.run(self.exit_stack.aclose())
        finally:
            self.bg.close()
            self.bg = None
            self.session = None
            self.exit_stack = AsyncExitStack()

    def __enter__(self):
        if self.mode == "local":
            self.connect()
        elif self.mode == "stdio" and self.path:
            self.connect_to_server(self.path)
        elif self.mode != "stdio":
            self.connect()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
