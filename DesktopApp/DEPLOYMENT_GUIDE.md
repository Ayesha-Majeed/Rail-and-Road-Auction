# BookSync Deployment & Execution Guide

Congratulations on a successful build! This guide will walk you through exactly how to set up, place, and run the generated Windows executable (`BookSync.exe`).

## 1. Where to Find the Build
After the GitHub Action (or local PyInstaller build) finishes successfully, you will get a compressed file named **`BookSync-Windows-Portable.zip`**. 
Download this ZIP file to your Windows machine.

## 2. Where to Keep the Application
Since this is a "Portable" directory build (it contains its own environment and relies on local config files), **do NOT** place it inside restricted system folders like `C:\Program Files` or `C:\Windows`. The application needs read/write access to its own folder to save logs or update configurations.

**Recommended Locations:**
- `C:\BookSync\` (Best option)
- `D:\BookSync\`
- `C:\Users\YourUsername\Desktop\BookSync\`

**Steps:**
1. Extract the downloaded `BookSync-Windows-Portable.zip`.
2. Move the extracted `BookSync` folder to one of the recommended locations above.

## 3. Placing the AI Models
To keep the application size small, the heavy AI models are not bundled inside the `.exe`. You need to manually copy the `models` folder into the extracted directory.

1. Go to your project code folder (where you ran the build).
2. Copy the entire `models` folder (`DesktopApp/models`).
3. Paste this `models` folder directly inside your extracted `BookSync` directory, right next to `BookSync.exe`.

*Note: The app will specifically look for `yolo11x.pt`, `best.pt`, `phase5_best.pth`, and `val_embeddings.pt` inside the `models` folder.*

### 3.1 Placing the DocLayout YOLO Model
There is one specific file that the application expects in the **main** folder (not inside `models`):
- `doclayout_yolo_docstructbench_imgsz1024.pt`

Please ensure this file is placed directly next to `BookSync.exe`. If you put it inside the `models` folder, the app will say it is missing.

## 4. Prerequisites Before Running
Because your application uses local AI models for Vision and Text processing, you must have **Ollama** installed and running on the target machine.

1. Install [Ollama for Windows](https://ollama.com/).
2. Open a Windows Command Prompt (cmd) or PowerShell.
3. Pull the required models (if you haven't already) by running:
   ```cmd
   ollama run minicpm-v:latest
   ollama run llama3.2:1b
   ```
4. Ensure the Ollama background service is running in your system tray.

### 4.1 Offline Grounding DINO Setup (If No Internet)
The Grounding DINO model is managed by the `transformers` library. Normally, it downloads automatically from the internet on the first run. If the target Windows PC has **no internet connection** or the automatic download fails, you must manually copy the cache:

1. On your Windows PC, go to `C:\Users\<YourUsername>\`.
2. Create a folder named `.cache` (if it doesn't exist).
3. Inside `.cache`, create a folder named `huggingface`.
4. Inside `huggingface`, create a folder named `hub`.
5. Extract the provided `GroundingDINO_Offline_Cache.zip`.
6. Copy the extracted `models--IDEA-Research--grounding-dino-base` folder and paste it inside the `hub` folder.

Your final path should look exactly like this:
`C:\Users\<YourUsername>\.cache\huggingface\hub\models--IDEA-Research--grounding-dino-base`

## 5. Configuration (Optional but Important)
Inside your extracted folder, you will see two important configuration files:
- `.env`: Contains your MongoDB connection string, Database name, and API keys.
- `sync_config.json`: Contains your synchronization preferences.

If you need to change the database credentials or update the Google Books API Key, open the `.env` file in Notepad and update the values before launching the app.

### 5.1 Changing Paths Without a New Build
Put a `.env` file **next to `BookSync.exe`**. The app reads it first, before the copy packed inside the build. Restart the app after editing it.

All path keys are optional. If one is not set, the app looks in the `models` folder next to `BookSync.exe`.

```
# Folder with phase5_best.pth, val_embeddings.pt, best.pt, yolo11x.pt, easyocr/, torch/ ...
MODELS_DIR=D:\BookSync\models

# Optional: point to individual files instead
VAL_EMBEDDINGS_PATH=D:\BookSync\models\val_embeddings.pt
TEMP_EMBEDDINGS_PATH=D:\BookSync\models\temp_embeddings.pt
PHASE5_WEIGHTS_PATH=D:\BookSync\models\phase5_best.pth
YOLO_PARTS_MODEL_PATH=D:\BookSync\models\best.pt
YOLO_TRAIN_MODEL_PATH=D:\BookSync\models\yolo11x.pt

# Database
MONGO_URI=...
DB_NAME=...
COLLECTION=...
```

The class list on the **Add New Class** page comes from `val_embeddings.pt` plus `temp_embeddings.pt`. New classes are saved to `temp_embeddings.pt`. If the list says "No existing labels found", check that `val_embeddings.pt` is in the folder above.

## 5. How to Run the App
1. Open your extracted `BookSync` folder.
2. Scroll down until you find **`BookSync.exe`** (it will have an Application icon).
3. Double-click **`BookSync.exe`**.
4. A console window may flash briefly (or stay open for logs depending on PyInstaller windowed mode), and then your Desktop Application UI will launch.

### Troubleshooting / Tips:
- **Missing Models?** If the app freezes on a specific task, ensure Ollama is running and both models (`minicpm-v`, `llama3.2`) are fully downloaded.
- **Permission Errors?** Right-click `BookSync.exe` and select **"Run as Administrator"** if you placed the folder in a location that restricts read/write access.
- **Antivirus Warnings?** Windows Defender or other Antivirus software sometimes falsely flags newly created `.exe` files. If this happens, you may need to add the `BookSync` folder to your antivirus exclusions.
