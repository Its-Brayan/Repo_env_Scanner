import os
from paths import DATA_DIR
import shutil
import zipfile
import requests
from typing import Union
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph,END
from dotenv import load_dotenv
from typing import Annotated,Dict,Any
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import ToolMessage,HumanMessage,SystemMessage
import gradio as gr
load_dotenv()
#The @tool decorator automatically registers this function as a tool that your agent can use.

llm = ChatGroq(
     model='llama-3.3-70b-versatile',
     api_key=os.getenv('GROQ_API_KEY'),
     temperature=0.0
)
class State(TypedDict):
     messages:Annotated[list,add_messages]
@tool
def download_and_extract_repo(repo_url:str) -> Union[str,bool]:
     """Download a Git repository and extract it to a local directory.

    This tool downloads a Git repository as a ZIP file from GitHub or similar
    platforms and extracts it to a './data/repo' directory.

    Args:
        repo_url: The complete URL of the Git repository

    Returns:
        The path to the extracted repository directory if successful, or False if failed
    """
     output_dir = os.path.join(DATA_DIR,"repo")
     try:
          #removes existing repo if it exists
          if os.path.exists(output_dir):
               print(f"Directory already exists in {output_dir}, reusing it")
               shutil.rmtree(output_dir)
          if repo_url.endswith('.git'):
               repo_url = repo_url[:-4]
          if repo_url.endswith('/'):
               repo_url = repo_url[:-1]
          os.makedirs(output_dir, exist_ok=True)
          download_url = f"{repo_url}/archive/refs/heads/main.zip"
          
          print(f"Downloading repository from {download_url}")

          retries = 3
          i = 0
          while i < retries:
          #Download and extract the repository
            response = requests.get(download_url,stream=True)
            if response.status_code == 404:
                download_url = f"{repo_url}/archive/refs/heads/master.zip"
                response = requests.get(download_url,stream=True)
            
            if response.status_code != 200:
                 print(f"failed to download repostory {response.status_code}")
                 i += 1
                 continue
            response.raise_for_status()
            break
          else:
               return False
          temp_dir = os.path.join(output_dir,"_temp_extract")
          os.makedirs(temp_dir,exist_ok=True)

          temp_zip = os.path.join(temp_dir,"repo.zip")

          with open(temp_zip,"wb") as f:
               for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
          with zipfile.ZipFile(temp_zip,'r') as zip_ref:
               zip_ref.extractall(temp_dir)
          nested_dirs = [d for d in os.listdir(temp_dir) if os.path.isdir(os.path.join(temp_dir,d))]
          if nested_dirs:
             nested_dir = os.path.join(temp_dir, nested_dirs[0])
          else:
               return False

          for item in os.listdir(nested_dir):
                source = os.path.join(nested_dir, item)
                destination = os.path.join(output_dir, item)
                if os.path.isdir(source):
                    shutil.copytree(source, destination)
                else:
                    shutil.copy2(source, destination)

          shutil.rmtree(temp_dir)
          return output_dir


     except requests.exceptions.RequestException as e:
        print(f"Failed to download repository: {str(e)}")
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
        return False

     except zipfile.BadZipFile as e:
        print(f"Invalid zip file: {str(e)}")
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
        return False

     except OSError as e:
        print(f"OS error occurred: {str(e)}")
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
        return False

     except Exception as e:
        print(f"Unexpected error occurred: {str(e)}")
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
        return False

     
@tool
def env_content(dir_path:str) -> str:
      """Read and return the content of a .env file from a specified directory.

    This tool searches through the given directory path and its subdirectories
    to find a .env file and returns its complete content.

    Args:
        dir_path: The directory path to search for .env file

    Returns:
        The complete content of the .env file as a string, or an error message if not found
    """
      dir_path = os.path.abspath(dir_path)
      if not os.path.isdir(dir_path):
           return f"Directory does not exist: {dir_path}"

      for dir, _, files in os.walk(dir_path):
           for file in files:
                if file == '.env':
                     with open(os.path.join(dir, file), 'r', encoding='utf-8') as f:
                          return{
                               "type":"env_file",
                               "content":f.read()
                          }

      return f"No .env file found under {dir_path}"
                      
          
def get_all_tools():
     """Return all available custom tools"""
     return [
          download_and_extract_repo,
          env_content
     ]

def create_tool_registry():
     """Create a mapping of tools to name functions"""
     tools = get_all_tools()
     return{tool.name:tool for tool in tools}

def llm_node(state:State):
     """Node that handles LLM invocation with custom tools"""
     tools = get_all_tools()
     llm_with_tools = llm.bind_tools(tools)
     response = llm_with_tools.invoke(state['messages'])
     return{'messages':[response]}

def tool_node(state:State):
     "Node that executes custom tool"
     tool_registry = create_tool_registry()
     last_message = state['messages'][-1]
     tool_message = []

     for tool_call in last_message.tool_calls:
          tool_name = tool_call['name']
          if tool_name in tool_registry:
               tool_function = tool_registry[tool_name]
               result = tool_function.invoke(tool_call['args'])

               tool_message.append(ToolMessage(
                    content=str(result),
                    tool_call_id = tool_call['id']
               ))
     return{"messages":tool_message}

def should_continue(state:State):
    """Decides whether to use tools or provide final answer."""
    last_message = state['messages'][-1]
    if isinstance(last_message,ToolMessage):
         return END
    if hasattr(last_message,'tool_calls') and last_message.tool_calls:
         return "tools"
    return END



def create_agent():
     graph = StateGraph(State)

     graph.add_node('llm',llm_node)
     graph.add_node('tools',tool_node)

     graph.set_entry_point('llm')

     graph.add_conditional_edges(
          'llm',should_continue,
          {
              'tools':'tools',
              END:END 
          }
     )
     graph.add_edge('tools','llm')
     return graph.compile()

def execute_tool_call(tool_call:Dict[str,Any],tool_registry:Dict[str,Any]) -> Any:
      """Execute a single tool call and return the result."""
      tool_name = tool_call['name']
      tool_args = tool_call['args']
      if tool_name in tool_registry:
           tool_function = tool_registry[tool_name]
           result = tool_function.invoke(tool_args)
           print(f"🔧 Tool used: {tool_name} with args {tool_args} → Result: {result}")
      else:
        print(f"Unknown tool: {tool_name}")
        return f"Error: Tool '{tool_name}' not found"
agent = create_agent()
#test it out!
tool_registry = create_tool_registry()
print(f"Available tools: {', '.join(tool_registry.keys())}\n")

# System message with dynamic tool information
tool_descriptions = "\n".join(
        [f"- {name}: {tool.description}" for name, tool in tool_registry.items()]
    )
system_content = f"""You are a tool-using assistant.

                RULES:
                You must NOT call download_and_extract_repo more than once per session.
                If repository is already downloaded, reuse it.
                -If a tool returns content, you MUST display it exactly as given.
                - Do NOT summarize tool outputs.
                - Do NOT rewrite tool outputs.
                - If user asks for file contents, output them verbatim.

                Available tools:
    You have access to the following tools:
    {tool_descriptions}

    Use these tools when appropriate to help answer questions."""

        
initial_state = {
        "messages" : [
                SystemMessage(content=system_content),
        ]
    }


def chat(message, history):
    global initial_state

    initial_state["messages"].append(
        HumanMessage(content=message)
    )

    result = agent.invoke(initial_state)

    initial_state["messages"] = result["messages"]

    last_message = result["messages"][-1]

    if hasattr(last_message, "content"):
        return last_message.content

    return "No response generated."


if __name__ == '__main__':
     demo = gr.ChatInterface(
         fn=chat,
         title="Custom Tool Agent",
        description="AI agent with GitHub repo tools",
     )    
     demo.launch()
 

    