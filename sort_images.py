import pandas as pd
import os
import shutil

# --- Configuration ---
# Path to the CSV file with the labels
csv_file_path = 'classes.csv' 

# Path to the folder where all the training images are currently located
source_train_folder = 'data/train' 

# --- Script Starts Here ---

# 1. Load the label data
try:
    df = pd.read_csv(csv_file_path)
except FileNotFoundError:
    print(f"Error: The file '{csv_file_path}' was not found.")
    print("Please make sure the CSV file is in the same directory as this script.")
    exit()

# Clean up column names (remove any leading/trailing spaces)
df.columns = df.columns.str.strip()

# Get the list of class names from the DataFrame columns (excluding 'filename')
class_names = [col for col in df.columns if col != 'filename']

# Rename 'Dog' to 'wolf' to match the competition's requirements
# This is a dictionary for renaming, easily adaptable if there are other changes
rename_map = {'Dog': 'wolf'}
class_folders = [rename_map.get(name, name.lower()) for name in class_names]

print(f"Found classes: {class_names}")
print(f"Creating folders named: {class_folders}\n")


# 2. Create the subfolders for each class
for folder_name in class_folders:
    folder_path = os.path.join(source_train_folder, folder_name)
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        print(f"Created folder: {folder_path}")

# 3. Move each file to its correct class folder
moved_count = 0
not_found_count = 0

for index, row in df.iterrows():
    # Find which column has the '1' to determine the class
    image_class = ''
    for class_name in class_names:
        if row[class_name] == 1:
            # Get the correct folder name (e.g., 'Dog' -> 'wolf')
            image_class = rename_map.get(class_name, class_name.lower())
            break
            
    if not image_class:
        continue # Skip if no class is found for this row

    filename = row['filename']
    source_path = os.path.join(source_train_folder, filename)
    destination_path = os.path.join(source_train_folder, image_class, filename)

    # Check if the source file exists before moving
    if os.path.exists(source_path):
        shutil.move(source_path, destination_path)
        moved_count += 1
    else:
        # It's possible the file is already in the correct folder or doesn't exist
        not_found_count += 1

    # Print progress update
    if (index + 1) % 500 == 0:
        print(f"Processed {index + 1} / {len(df)} files...")

print("\n--- Sorting Complete! ---")
print(f"Successfully moved {moved_count} files.")
if not_found_count > 0:
    print(f"Could not find {not_found_count} files in the source directory (they may have been moved already).")

