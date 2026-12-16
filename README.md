# NexaCore

**NexaCore** is a Windows desktop voice-automation assistant developed as a BTech Computer Science and Engineering minor project. It provides voice-driven controls for common laptop tasks and displays a floating on-screen orb to show its current state.

> This project is under active development. Features may behave differently depending on the Windows version, hardware, permissions, and installed applications.

## Features

- Voice command recognition using Faster-Whisper (`small.en`).
- Floating NexaCore orb with idle, listening, thinking, and speaking states.
- Open installed applications and websites.
- Google and YouTube searches, plus universal typing/search in the currently focused field.
- Dictation into the active application.
- System volume and screen-brightness controls.
- Media playback controls for supported players and browser media.
- Screenshot capture and preview.
- Open files and folders, and manage application windows and browser tabs.
- Windows power actions such as lock, restart, and shutdown.

## Architecture

1. **Audio input:** `sounddevice` captures microphone audio.
2. **Speech recognition:** Faster-Whisper transcribes spoken commands using the `small.en` model on the CPU.
3. **Command processing:** Python routes the recognized text to the relevant automation function.
4. **Desktop automation:** PyAutoGUI, Windows APIs, pycaw, and screen-brightness-control perform supported actions.
5. **Feedback:** The Tkinter/Pillow orb and text-to-speech feedback communicate the assistant state and results.

## Requirements

- Windows 10 or Windows 11.
- Python 3.10 or newer (64-bit recommended).
- A working microphone and speakers.
- Internet access on first run so Faster-Whisper can obtain its model if it is not already cached.
- Hardware support for brightness control; some external monitors do not expose brightness controls.

## Installation

Open PowerShell in the project directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If Windows blocks virtual-environment activation, you can install dependencies using the environment's Python executable directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

```powershell
python NexaCore.py
```

The first run may take longer while the speech-recognition model is downloaded and loaded.

## Example voice commands

Speak clearly and use the command patterns supported by the current implementation. Examples include:

- `open Chrome`
- `search Python tutorial enter` (first focus the desired search/text field)
- `type Hello Mahendar enter` (first focus the destination field)
- `increase volume`
- `set brightness to 70`
- `take screenshot`
- `play music`

The universal `search` and `type` commands send keystrokes to the currently focused control. They do not independently locate or verify a search box. Pressing Enter may submit a form or activate the focused control, depending on the application.

## Safety and privacy

- Review commands before using actions that close applications, lock the computer, restart, or shut down Windows.
- Do not use voice typing to enter passwords or other sensitive information.
- Keep API keys, credentials, personal files, recordings, and local configuration out of this public repository.
- Microphone behavior depends on the current source implementation and operating-system permissions. Review it before running the application.

## Project status

This is a student project and is provided for learning, demonstration, and experimentation. Compatibility and reliability are not guaranteed on every Windows device or third-party application.

## License

No license has been selected yet. Until a license is added, the default copyright rules apply; others should not assume they have permission to reuse, modify, or redistribute the code.
