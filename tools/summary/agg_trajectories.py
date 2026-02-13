import json
from pathlib import Path

def aggt(all_subdirs, src_name, json_name):
    all_trajectories = []
    for subdir in all_subdirs:
        subdir_path = Path(subdir) 
        file_path = subdir_path / "prepares.json"
        
        if not file_path.exists():
            print(f"Warning: {file_path} not found.")
            continue
            
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                traj = json.load(file)
            
            updated_traj = [{"name": subdir_path.name, **msg} for msg in traj]
            all_trajectories.extend(updated_traj)
            
        except (json.JSONDecodeError, Exception) as e:
            print(f"Error processing {file_path}: {e}")
            
    with open(json_name, "w", encoding="utf-8") as file:
        json.dump(all_trajectories, file, indent=4, ensure_ascii=False)