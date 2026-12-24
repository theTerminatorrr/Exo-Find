from pathlib import Path

folders = ["data/raw", "data/processed", "notebooks", "src", "app", "models"]
files = [
    "src/data_loader.py", "src/preprocessing.py", "src/model.py",
    "src/train.py", "src/evaluate.py", "src/predict.py",
    "app/streamlit_app.py", "app/utils.py",
    "requirements.txt", "Dockerfile", "README.md", ".gitignore",
]

for folder in folders:
    Path(folder).mkdir(parents=True, exist_ok=True)

for file in files:
    Path(file).touch(exist_ok=True)  # does not overwrite existing content

print("Project structure ready.")