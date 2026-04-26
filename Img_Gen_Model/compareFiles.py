import os
import filecmp

def find_matching_files(folder1, folder2):
    # list files in both folders
    files1 = set(os.listdir(folder1))
    files2 = set(os.listdir(folder2))
    
    # find common files by name
    matching_files = files1.intersection(files2)
    return matching_files

def compare_files(folder1, folder2, matching_files):
    mismatches = []
    for file_name in matching_files:
        file1_path = os.path.join(folder1, file_name)
        file2_path = os.path.join(folder2, file_name)
        
        # fompare the contents of each file
        if not filecmp.cmp(file1_path, file2_path, shallow=False):
            mismatches.append(file_name)
    
    return mismatches

def main():
    folder1 = "Diffusion_Testing/images/"
    folder2 = "Diffusion_Testing/masks/"
    
    # find matching files and compare their content
    matching_files = find_matching_files(folder1, folder2)
    mismatches = compare_files(folder1, folder2, matching_files)
    
    if mismatches:
        print("Mismatched files:")
        for file in mismatches:
            print(file)
    else:
        print("All matching files are identical.")

if __name__ == "__main__":
    main()