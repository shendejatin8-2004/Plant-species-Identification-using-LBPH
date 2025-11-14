

# Libraries Used
import os
import random
import cv2
import time
import numpy as np
from tkinter import *
from tkinter import font
from tkinter import filedialog
from PIL import Image, ImageTk
import plant_classifier
import plant_leave_detection


# Interval between switching to next image in input-set
SWITCH_IMAGE_INTERVAL = 2.5

# Some global data
pred_label, pred_prob = "None", "None"
img_filenames = []
img_indx = 0
dir_flag = False

# Initializes TKinter
screen = Tk()
screen.geometry("960x480")
screen.title("Plant Leaves Classifier (JATIN SHENDE)")
screen.configure(bg="#000000")

# Callback function that updates TK's GUI
def tk_show_update_screen():
    global pred_label, pred_prob, dir_flag, img_filenames, img_indx, SWITCH_IMAGE_INTERVAL
    if(dir_flag == False):
        # A single input-image is always placed at index '0' of array
        img_indx = 0
    elif(dir_flag == True):
        # Image preprocessing : Loading --> Resizing
        input_img = cv2.imread(img_filenames[img_indx])
        input_img = cv2.resize(input_img, (640, 480))
        # Getting ROI from input-image : Plant leaf detection
        leaves, locs, count = plant_leave_detection.detect(input_img, (100*100), (640*480))
        # In case if leaves are detected
        if(count > 0):
            # Considering 1st detected leaf
            img_dim = locs[0]
            # Preprocessing cropped leaf image portion : Resizing --> Converting to GRAYSCALE
            img_small = cv2.resize(leaves[0], (160, 120))
            img_gray = cv2.cvtColor(img_small, cv2.COLOR_BGR2GRAY)
            # Feeding forward into the ANN arch. to get predictions
            pred_label, pred_indx, pred_prob = plant_classifier.predict(img_gray)
            # Drawing bounding-box around ROI (leaf)
            input_img = cv2.rectangle(input_img,\
                                      (img_dim[0], img_dim[1]),\
                                      (img_dim[0]+img_dim[2], img_dim[1]+img_dim[3]),\
                                      (0, 0, 255),
                                      5)
            # Puting predicted species label with its conf.score into the display image
            input_img = cv2.putText(input_img,
                                    "{}({:.3f}%)".format(pred_label, pred_prob[pred_indx]*100.0),\
                                    (img_dim[0], img_dim[1]-10),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6, (0, 255, 0),
                                    1, cv2.LINE_AA)
            # Preprocessing image for TK's GUI
            img = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)
            imgtk = ImageTk.PhotoImage(image = img)
            tk_img_frame.imgtk = imgtk
            # Set image into the TK GUI
            tk_img_frame.configure(image=imgtk)

            # Updating plant spcecies leables & scores on right-side region of GUI
            for i in range(len(plant_classifier.labels)):
                fg="#FFFFFF"
                if(plant_classifier.labels[i] == pred_label):
                    fg="#FF0000"
                tk_pred_classes[i].configure(text="{} --> {:.3f}%"\
                                             .format(plant_classifier.labels[i],\
                                                     pred_prob[i]*100.0),\
                                             fg=fg)
        else:
            pred_label = "None"

        # Switching to the next input-image in set (in case if directory is selected)
        img_indx = img_indx + 1
        if(img_indx == len(img_filenames)):
            img_indx = 0

    # Updating prediction label onto the GUI
    tk_prediction_label.configure(text="Pred : " + pred_label)

    # Callback retrigger after certain timeframe
    tk_img_frame.after((50 if(len(img_filenames) <= 1) else int(SWITCH_IMAGE_INTERVAL*1000)),\
                       tk_show_update_screen)

# Button callback function to select a single input-image
def browse_img_button_callback():
    global pred_label, pred_prob, dir_flag, img_filenames, img_indx
    filename = filedialog.askopenfilename(initialdir = "./",
                                          title = "Select an 80x80 image file",
                                          filetypes = (("all files", "*.*"),
                                                       ("Text files", "*.txt*")))
    if(os.path.exists(filename)):
        dir_flag = False
        img_indx = 0
        img_filenames = [filename]
        dir_flag = True

# Button callback function to select set of inputs (directory consists of images)
def browse_dir_button_callback():
    global img_filenames, dir_flag
    dirname = filedialog.askdirectory()
    if(os.path.exists(dirname)):
        dir_flag = False
        img_indx = 0
        img_filenames = [os.path.join(dp, fn)\
                         for dp, dn, filenames in os.walk(dirname)\
                         for fn in filenames\
                         if (os.path.splitext(fn)[1] == '.JPG' or\
                         os.path.splitext(fn)[1] == '.jpg')]
        if(len(img_filenames) > 0):
            random.shuffle(img_filenames)
            dir_flag = True

# Init, configure TK GUI components
tk_img_frame = Label(screen)
tk_img_frame.grid(row=0, column=0)

tk_prediction_label = Label(screen,
                            text="Pred: " + pred_label,
                            bg="#000000",
                            fg="#00FFFF",
                            font=('Segoe UI Semibold', 16))
tk_prediction_label.place(x=650, y=10)

tk_pred_classes = []
for i in range(len(plant_classifier.labels)):
    tk_pred_class = Label(screen,
                          text=plant_classifier.labels[i],
                          bg="#000000",
                          fg="#FFFFFF",
                          font=('Segoe UI Semibold', 14))
    tk_pred_class.place(x=650, y=((26*i)+170))
    tk_pred_classes.append(tk_pred_class)

browse_img_button_obj = Button(screen,
                               text ="Browse Image",
                               bg="#FFFFFF",
                               fg="#000000",
                               font=('Segoe UI Semibold', 14),
                               command = browse_img_button_callback)
browse_img_button_obj.place(x=710, y=60)

browse_dir_button_obj = Button(screen,
                               text ="Browse Folder",
                               bg="#FFFFFF",
                               fg="#000000",
                               font=('Segoe UI Semibold', 14),
                               command = browse_dir_button_callback)
browse_dir_button_obj.place(x=710, y=120)

# Execution starts from here
if(__name__ == "__main__"):
    tk_show_update_screen()
    screen.mainloop()
