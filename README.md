# Python AI Terminal Chatbot

A Python terminal chatbot matching the VS Code terminal layout, powered by the Google Gemini API.

## Where to Put Your Gemini API Key

Open the `.env` file in this folder (`chatbot.py` and `.env` are side-by-side) and replace `PASTE_YOUR_GEMINI_API_KEY_HERE` with your key from Google AI Studio:

```env
GEMINI_API_KEY=AIzaSy...your_key_here
GEMINI_MODEL=gemini-flash-lite-latest
```

*(Alternatively, set `$env:GEMINI_API_KEY = "your_key_here"` in PowerShell before running.)*

## How to Run

Open the terminal in VS Code inside this folder and run:

```bash
python chatbot.py
```

If `python` is not recognized on Windows, run:

```powershell
& "$env:LOCALAPPDATA\Python\bin\python.exe" chatbot.py
```

## Running Tests

```bash
python -m unittest test_chatbot.py -v
```
