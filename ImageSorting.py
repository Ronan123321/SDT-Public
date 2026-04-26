import os
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk


try:
    from send2trash import send2trash
    use_send2trash = True
except ImportError:
    use_send2trash = False
    import shutil

folder_path = "unsplash_images/keeped_images/"  

if not os.path.exists(folder_path):
    print("Folder not found:", folder_path)
    exit(1)

extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.gif')

image_files = [
    os.path.join(folder_path, f) for f in os.listdir(folder_path)
    if f.lower().endswith(extensions)
]
if not image_files:
    print("No images found in folder:", folder_path)
    exit(1)

current_image_index = 0
current_image_path = None

root = tk.Tk()
root.title("Image Review")
root.geometry("450x500")  

label = tk.Label(root)
label.pack(padx=10, pady=10)

def show_image(index):
    global current_image_index, current_image_path, img
    if index >= len(image_files):
        messagebox.showinfo("Finished", "no more images to display.")
        root.destroy()
        return
    current_image_index = index
    current_image_path = image_files[index]

    try:
        pil_image = Image.open(current_image_path)
    except Exception as e:
        messagebox.showerror("Error", f"failed to open image:\n{e}")
        next_image()
        return

    pil_image.thumbnail((400, 400))
    img = ImageTk.PhotoImage(pil_image)
    label.config(image=img)
    label.image = img  # prevent garbage collection

    root.title(f"Reviewing: {os.path.basename(current_image_path)}")

def delete_current_image():
    if use_send2trash:
        try:
            send2trash(current_image_path)
            messagebox.showinfo("Deleted", f"{os.path.basename(current_image_path)} moved to trash.")
        except Exception as e:
            messagebox.showerror("Error", f"error moving file to trash:\n{e}")
    else:
        backup_dir = os.path.join(folder_path, "deleted_images")
        if not os.path.exists(backup_dir):
            os.mkdir(backup_dir)
        new_path = os.path.join(backup_dir, os.path.basename(current_image_path))
        try:
            shutil.move(current_image_path, new_path)
            print("Deleted", f"{os.path.basename(current_image_path)} moved to deleted_images.")
        except Exception as e:
            messagebox.showerror("Error", f"error moving file:\n{e}")
    next_image()

def move_to_keep():
    backup_dir = os.path.join(folder_path, "keeped_images")
    if not os.path.exists(backup_dir):
        os.mkdir(backup_dir)
    new_path = os.path.join(backup_dir, os.path.basename(current_image_path))
    try:
        shutil.move(current_image_path, new_path)
        print("Keeped", f"{os.path.basename(current_image_path)} moved to keepd_images.")
    except Exception as e:
        messagebox.showerror("Error", f"error moving file:\n{e}")
    next_image()

def keep_current_image():
    move_to_keep()

def next_image():
    show_image(current_image_index + 1)


button_frame = tk.Frame(root)
button_frame.pack(side="bottom", pady=10)

btn_keep = tk.Button(button_frame, text="Keep", width=10, command=keep_current_image)
btn_keep.pack(side="left", padx=5)

btn_delete = tk.Button(button_frame, text="Delete", width=10, command=delete_current_image)
btn_delete.pack(side="left", padx=5)

show_image(0)
root.mainloop()
