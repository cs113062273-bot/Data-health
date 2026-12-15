import os
import shutil

PROCESSED_DIR = "./processed-data"
SOURCE_DIR = "./processed-data/samples" 

def group_patients():
    if not os.path.exists(SOURCE_DIR):
        print(f"Source directory {SOURCE_DIR} not found.")
        return

    # Count how many files are moved
    moved_count = 0

    for file_name in os.listdir(SOURCE_DIR):
        if file_name.lower().endswith(('.jpg', '.jpeg', '.png')):
            # Since format is always something like "01-1.jpg" or "01-1a.jpg",
            # splitting by '-' gives us the patient ID prefix (e.g., "01")
            patient_id = file_name.split('-')[0]
            
            # Create a dedicated folder for this patient
            patient_folder = os.path.join(PROCESSED_DIR, f"patient_{patient_id}")
            os.makedirs(patient_folder, exist_ok=True)
            
            # Copy the file into the patient's folder
            src_path = os.path.join(SOURCE_DIR, file_name)
            dst_path = os.path.join(patient_folder, file_name)
            
            shutil.copy(src_path, dst_path)
            moved_count += 1

    print(f"Grouping complete! Successfully organized {moved_count} images into patient folders.")

if __name__ == "__main__":
    group_patients()