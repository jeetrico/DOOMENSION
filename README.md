[![DOOMENSION - Developed by JEET BANERJEE](./DOOMENSION_COVER.jpeg)](https://youtu.be/4D-rRvzFHcc)

<div align="center">

# 🔮 DOOMENSION

### REALITY AT YOUR FINGERTIPS

**Developed and customised by JEET BANERJEE**

A Doctor Doom-inspired real-time hand gesture and dimensional visual effects engine powered by Python, OpenCV and MediaPipe.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=for-the-badge)
![Windows](https://img.shields.io/badge/Windows-0078D4?style=for-the-badge&logo=windows&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![Version](https://img.shields.io/badge/Version-1.0.0-brightgreen?style=for-the-badge)

</div>

---

## 🎬 Official Demonstration

Watch DOOMENSION in action, including its real-time gesture controls, magical shields, interactive video portals and custom interface.

[![DOOMENSION Official Demonstration](https://img.youtube.com/vi/4D-rRvzFHcc/maxresdefault.jpg)](https://youtu.be/4D-rRvzFHcc)

▶️ [Watch the complete demonstration on YouTube](https://youtu.be/4D-rRvzFHcc)

---

## 🌌 What is DOOMENSION?

DOOMENSION is a Python-based interactive visual effects software project inspired by the mystical powers of Doctor Doom.

Using computer vision and real-time hand tracking, DOOMENSION transforms ordinary hand movements into interactive magical energy shields and flexible dimensional video portals.

No physical controllers are required. Your hands become the interface.

---

## ✨ Key Features

- Real-time hand tracking and gesture recognition
- Interactive magical energy shields
- Flexible, gesture-controlled video portals
- Dynamic portal resizing and twisting
- Automatic video discovery
- Sequential video playback with continuous looping
- Smart video pause and resume
- Integrated video audio playback
- Adjustable volume and mute controls
- Eight selectable magical colours
- Full HD rendering
- Optional 4K cinematic rendering
- Resizable output window
- Fullscreen mode
- Adjustable video aspect ratio
- Real-time FPS monitoring
- Screenshot capture
- Debug and tracking visualisation
- Custom interface featuring JEET BANERJEE branding
- Included instructional video

---

## 🎨 Magical Colour Modes

| Colour | Theme |
|---|---|
| 🟢 Doom Green | Signature magical energy |
| 🔵 Cyan Blue | Dimensional energy |
| 🩷 Mystic Pink | Mystical power |
| 🟠 Golden Orange | Cosmic energy |
| 🔴 Scarlet Red | Chaos energy |
| 🔵 Electric Blue | Electric power |
| ⚪ Pure White | Pure energy |
| 🟣 Mystic Purple | Dark dimensional energy |

Press **C** to cycle through the available colours.

---

## 🖐️ Gesture Controls

| Gesture | Action |
|---|---|
| Open palm | Activate magical energy shield |
| L gesture with both hands | Open dimensional video portal |
| Move both hands apart | Expand the portal |
| Move both hands closer | Shrink the portal |
| Rotate or twist hands | Manipulate portal geometry |
| Close both fists | Close the portal |
| Remove a hand from tracking | Pause portal playback |
| Reopen the portal | Resume video playback |

---

## ⌨️ Keyboard Shortcuts

| Key | Function |
|---|---|
| F | Toggle fullscreen |
| V | Change video aspect mode |
| H | Show or hide interface |
| C | Change magical colour |
| M | Mute or unmute audio |
| + | Increase volume |
| - | Decrease volume |
| S | Capture screenshot |
| D | Toggle debug mode |
| ESC | Exit fullscreen or application |
| Q | Quit application |

---

## 💻 System Requirements

- Windows 10 or Windows 11
- Python 3.13 recommended
- Webcam or compatible external camera
- Working audio output
- Internet connection for initial dependency installation

A capable processor is recommended for higher rendering resolutions.

Actual FPS depends on camera capabilities, hardware performance, video resolution and rendering settings.

---

## 🚀 Installation Guide

### Step 1: Download the project

Clone the repository:

```bash
git clone https://github.com/jeetrico/DOOMENSION.git
cd DOOMENSION
```

Alternatively, click the green **Code** button on GitHub and select **Download ZIP**.

Extract the downloaded ZIP file.

### Step 2: Create a Python virtual environment

Open PowerShell or the VS Code terminal inside the project folder.

```powershell
python -m venv venv
```

### Step 3: Install dependencies

```powershell
.\venv\Scripts\python.exe -m pip install --upgrade pip
```

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 4: Launch DOOMENSION

Double-click:

```text
START_DOOMENSION.bat
```

Alternatively, launch manually:

```powershell
.\venv\Scripts\python.exe hand_fx\hand_fx.py --live
```

---

## 🎥 Cinematic Rendering Mode

For higher-resolution cinematic visuals, launch:

```text
START_CINEMATIC.bat
```

This mode is intended for capable hardware and may reduce FPS compared with standard Full HD rendering.

---

## 📂 Automatic Video Playlist

DOOMENSION automatically discovers supported video files inside the `assets` folder.

An instructional video is included with the repository:

```text
assets/Jeet_Banerjee_msg.mp4
```

You can add, remove or replace video files without modifying the Python source code.

### Supported video formats

- MP4
- MKV
- MOV
- AVI
- WEBM
- M4V
- MPG
- MPEG
- WMV

Videos are discovered in alphabetical order and played sequentially in a continuous loop.

When the portal closes, playback pauses. Reopening the portal resumes playback from the previous position.

Audio playback depends on the availability of compatible audio streams and installed dependencies.

---

## 📁 Project Structure

```text
DOOMENSION/
│
├── assets/
│   ├── Jeet_Banerjee_msg.mp4
│   └── README.md
│
├── hand_fx/
│   ├── models/
│   │   └── hand_landmarker.task
│   │
│   ├── hand_fx.py
│   ├── effects.py
│   ├── gestures.py
│   ├── powers.py
│   ├── smoothing.py
│   └── tracker.py
│
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── START_DOOMENSION.bat
└── START_CINEMATIC.bat
```

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Computer vision and rendering |
| MediaPipe | Real-time hand landmark detection |
| NumPy | Mathematical operations |
| Pygame | Audio playback |
| FFmpeg | Media and audio processing |

---

## ⚡ Performance Tips

- Use Full HD mode for everyday operation.
- Use cinematic mode for higher-resolution visuals.
- Ensure sufficient lighting for accurate hand tracking.
- Use a compatible external camera for improved image quality.
- Close unnecessary background applications.
- Use 720p or 1080p video assets for balanced performance.
- Keep both hands visible when manipulating the portal.

---

## 🔧 Troubleshooting

### Camera not detected

List available cameras:

```powershell
.\venv\Scripts\python.exe hand_fx\hand_fx.py --list-cameras
```

Select another camera:

```powershell
.\venv\Scripts\python.exe hand_fx\hand_fx.py --live --camera 1
```

### Low FPS

Use the standard launcher instead of cinematic mode.

### Missing Python dependencies

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Video not playing

Ensure that a supported video file is available inside the `assets` folder.

### No audio

Check the volume, mute status, video audio stream and installed audio dependencies.

---

## 👨‍💻 Developer

### JEET BANERJEE

Engineer | Content Creator | Creative Coding Enthusiast

DOOMENSION combines computer vision, interactive visual effects and creative programming to explore new ways of interacting with digital content.

- GitHub: https://github.com/jeetrico
- YouTube: https://youtu.be/4D-rRvzFHcc

---

## 📜 License and Attribution

This project incorporates and extends MIT-licensed components from doomfx.

Original copyright and applicable licence notices are retained in the LICENSE file.

See the LICENSE file for the applicable software licence terms.

Third-party models, libraries and media may be subject to their respective licence terms.

---

## ⚠️ Disclaimer

DOOMENSION is an independent, fan-inspired creative coding project.

It is not affiliated with, endorsed by or officially associated with Marvel Studios, Disney or their respective intellectual properties.

Users are responsible for ensuring that any additional media they use complies with applicable copyright and licensing requirements.

---

## ⭐ Support the Project

If you enjoy DOOMENSION:

- Star this repository.
- Share it with your friends.
- Watch the official YouTube demonstration.
- Report bugs through GitHub Issues.
- Suggest new features and improvements.

<div align="center">

# DOOMENSION

### REALITY AT YOUR FINGERTIPS

**Developed and customised by JEET BANERJEE**

⭐ Star this repository if you like the project!

</div>
