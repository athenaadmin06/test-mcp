import asyncio
import os
import json
from contextlib import AsyncExitStack

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

async def run_agent(query: str):
    # 1. Initialize Groq and the MCP Server
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    server_params = StdioServerParameters(command="python", args=["server.py"])
    
    async with AsyncExitStack() as stack:
        stdio, write = await stack.enter_async_context(stdio_client(server_params))
        session = await stack.enter_async_context(ClientSession(stdio, write))
        await session.initialize()
        
        mcp_response = await session.list_tools()
        agent_tools = [{
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.inputSchema
            }
        } for t in mcp_response.tools]
        
        print(f"-> Agent discovered tools: {[t.name for t in mcp_response.tools]}")
        
        # Start conversation history
        messages = [{"role": "user", "content": query}]
        
        # --- THE CONTINUOUS AGENTIC LOOP ---
        while True:
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile", 
                messages=messages,
                tools=agent_tools,
                tool_choice="auto"
            )
            
            response_message = response.choices[0].message
            
            # If the LLM doesn't want to call a tool, it's ready to give the final answer!
            if not response_message.tool_calls:
                print(f"\nFinal Answer:\n{response_message.content}")
                break # Exit the loop!
            
            # If it DOES want to call tools, save its request to the message history
            messages.append({
                "role": "assistant",
                "content": response_message.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments
                        }
                    } for tc in response_message.tool_calls
                ]
            })
            
            # Execute every tool call the LLM requested (Handles parallel execution!)
            for tool_call in response_message.tool_calls:
                tool_name = tool_call.function.name
                tool_args = json.loads(tool_call.function.arguments)
                
                print(f"-> Agent decided to call '{tool_name}' with arguments {tool_args}...")
                
                # Run the tool on the MCP server
                result = await session.call_tool(tool_name, arguments=tool_args)
                tool_result_text = result.content[0].text
                
                # Truncate the print output just so our terminal doesn't get completely spammed
                preview = tool_result_text[:60] + "..." if len(tool_result_text) > 60 else tool_result_text
                print(f"-> Tool executed successfully. Result: {preview}")
                
                # Pass the result back into the message history so the LLM can read it
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": tool_name,
                    "content": tool_result_text
                })

if __name__ == "__main__":
    test_query = "Fetch the top 5 stories on Hacker News right now. Summarize them into a neat markdown list, mentioning the title, score, and URL."
    print(f"User Query: {test_query}\n")
    asyncio.run(run_agent(test_query))