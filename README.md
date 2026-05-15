# custom_tool_agent

A small custom tool-enabled agent built with `langgraph`, `langchain-groq`, and `gradio`.

The project exposes a lightweight agent that can:
- download a GitHub repository archive and extract it into `data/repo`
- read and return the contents of a `.env` file from a specified directory
- orchestrate tool execution using a state graph and Groq LLM

## Project structure

- `app.py` - main application entry point and custom tool definitions
- `paths.py` - root path helpers for the `data` directory
- `requirements.txt` - Python dependencies
- `data/` - local data storage for downloaded repos and other files
- `data/repo/` - extracted repository target directory

## Key features

- `download_and_extract_repo(repo_url: str)`
  - downloads a GitHub repo ZIP archive
  - extracts its contents into `data/repo`
  - supports both `main` and `master` branches

- `env_content(dir_path: str)`
  - searches for a `.env` file under the provided directory
  - returns the file contents if found

- Graph-based agent flow
  - custom `StateGraph` that alternates between LLM inference and tool execution
  - uses `ChatGroq` from `langchain_groq`

## Requirements

Install dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Environment

Create a `.env` file in the project root with at least the Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

## Usage

Run the project with:

```bash
python app.py
```

The application initializes a Groq-backed LLM and provides custom tool behavior through the agent graph.

## Notes

- `paths.py` defines `DATA_DIR` as the local `data` folder.
- `data/repo/` is the extraction target for downloaded repositories.
- The repository includes a nested sample project under `data/repo/config/` and `data/repo/src/`.

## License

No license is specified in this repository.
