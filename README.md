# RetailAI Demand Forecasting

This project uses a custom HTML/CSS/JS frontend in `static/index.html` with a Flask backend in `server.py`.

## Run the app

1. Open terminal in project root:
   ```powershell
   cd "c:\College\SY\SEM4\EDI SEM 4"
   ```

2. Activate the virtual environment:
   ```powershell
   & ".venv\Scripts\Activate.ps1"
   ```
   If you are using `.venv-1`, use:
   ```powershell
   & ".venv-1\Scripts\Activate.ps1"
   ```

3. Start the backend server:
   ```powershell
   python server.py
   ```

4. Open the UI in your browser:
   ```text
   http://localhost:5000
   ```

## Notes

- `server.py` is the correct entrypoint for the custom UI.
- `app.py` is a legacy Streamlit app and should not be used for the current HTML/CSS/JS frontend.
- If you preview `static/index.html` directly from the file system, the app will still try to connect to `http://127.0.0.1:5000`.
