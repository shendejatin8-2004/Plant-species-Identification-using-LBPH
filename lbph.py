
import numpy as np

def get_lbph(img, gx, gy, bins):

    lbp = []
    lbp_hist = []
    
    if(len(img.shape) == 3):
        return lbp, lbp_hist

    in_h, in_w = img.shape
    lbp_w = (in_w-3)+1
    lbp_h = (in_h-3)+1

    lbp = np.zeros((lbp_h, lbp_w), dtype = np.uint8)
    
    for y in range(lbp_h):
        for x in range(lbp_w):
            out_pix = 0
            
            mid_pix = img[y+1, x+1]

            if(mid_pix > img[y+0, x+0]):
                out_pix |= (1 << 0)
            if(mid_pix > img[y+0, x+1]):
                out_pix |= (1 << 1)
            if(mid_pix > img[y+0, x+2]):
                out_pix |= (1 << 2)
            if(mid_pix > img[y+1, x+2]):
                out_pix |= (1 << 3)
            if(mid_pix > img[y+2, x+2]):
                out_pix |= (1 << 4)
            if(mid_pix > img[y+2, x+1]):
                out_pix |= (1 << 5)
            if(mid_pix > img[y+2, x+0]):
                out_pix |= (1 << 6)
            if(mid_pix > img[y+1, x+0]):
                out_pix |= (1 << 7)
            
            lbp[y, x] = out_pix

    lbp_hist = np.zeros((gx*gy*bins), dtype = np.uint32)
    
    for y in range(gy):
        for x in range(gx):
            for yy in range((lbp_h//gy)):
                for xx in range((lbp_w//gx)):
                    loc = ((x+(y*gx))*bins)+((((lbp[(yy+(y*(lbp_h//gy))), (xx+(x*(lbp_w//gx)))])/255)*bins))
                    loc = int(loc)
                    if(loc >= (gx*gy*bins)):
                        loc = (gx*gy*bins)-1
                        
                    if(lbp_hist[loc] < 255):
                        lbp_hist[loc] += 1

    lbp_hist = np.array(lbp_hist, dtype = float)
    lbp_hist /= np.max(lbp_hist)

    return(lbp, lbp_hist)
