'''
Plant Leaves Detection using HSV filtering
...
Author: SWAPPY404 <challaniswapnil98@gmail.com>
Date: 1-OCT-2024

BSD 3-Clause License

Copyright (c) 2024, SWAPPY404

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

'''

import cv2
import numpy as np
import os

hsv_filter_mask = [[[25, 33, 0], [100, 255, 255]]]

def hsv_filter(in_img, hsv_range):
    # Copy original image
    input_img = in_img.copy()
    # Convert the BGR image to HSV image.
    hsv = cv2.cvtColor(input_img, cv2.COLOR_BGR2HSV)
    # Set the lower and upper HSV range
    lower_range = np.array(hsv_range[0])
    upper_range = np.array(hsv_range[1])
    # Filter the image and get the binary mask
    mask = cv2.inRange(hsv, lower_range, upper_range)
    # You can also visualize the real part of the target color (Optional)
    res = cv2.bitwise_and(input_img, input_img, mask=mask)
    # Converting the binary mask to 3 channel image
    mask_3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    return(mask_3,input_img,res)

def detect(img, min_area, max_area):
    a, b, c = hsv_filter(img, hsv_filter_mask[0])
    gray_img = cv2.cvtColor(a.copy(), cv2.COLOR_BGR2GRAY)
    #canny = cv2.Canny(gray_img, 320, 240)
    contours, hierarchy = cv2.findContours(gray_img,\
                                           cv2.RETR_EXTERNAL,\
                                           cv2.CHAIN_APPROX_SIMPLE)
    img_set = []
    img_set_loc = []
    counter = 0
    for cnt in contours:
        x,y,w,h = cv2.boundingRect(cnt)
        if((w*h) > min_area and (w*h) < max_area):
            crop_img = img[y:y+h, x:x+w, 0:]
            img_set.append(crop_img)
            gray_img = cv2.rectangle(gray_img, (x,y), (x+w,y+h), (0,255,0), 2)
            img_loc = [x, y, w, h]
            img_set_loc.append(img_loc)
            counter += 1
    return(img_set, img_set_loc, counter)
