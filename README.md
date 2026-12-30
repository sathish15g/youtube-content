# YouTube Content

Code from my YouTube videos. Each video has its own folder with everything needed to run it.

## Videos

| # | Project | Topic | What it shows | Tech |
|---|---------|-------|---------------|------|
| 001 | [Seat booking agent](videos/001-seat-agent-langchain/) | Agents | An AI agent with human approval, retries and a model call limit | Python, LangChain |
| 002 | [Tiny language model](videos/002-tiny-llm/) | LLM basics | A small language model trained from zero, and why it guesses | Python, PyTorch |

## Folder structure

```text
youtube-content/
├── README.md                        # This index
└── videos/
    ├── _template/                   # Copy this to start a new video
    ├── 001-seat-agent-langchain/    # One folder per video
    │   ├── README.md
    │   ├── requirements.txt
    │   ├── seat_agent_langchain.py
    │   └── test_seat_agent.py
    └── 002-tiny-llm/
        ├── README.md
        ├── requirements.txt
        └── tiny_llm.py
```

## Run a project

```bash
git clone https://github.com/sathish15g/youtube-content.git
cd youtube-content/videos/001-seat-agent-langchain
```

Then follow the README in that folder.

## Add a new video

1. Copy `videos/_template` to `videos/NNN-short-name`, using the next number.
2. Add the code, its dependencies and a filled-in README.
3. Add a row to the table above, including its topic.

Once a video is published, don't rename or move its folder, because the video links to it.
Keep each folder independent: no imports from other videos, so old code keeps working as new videos are added.
Never commit API keys. Put them in a `.env` file, which git ignores.
