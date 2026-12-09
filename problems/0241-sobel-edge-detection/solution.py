import numpy as np

def sobel_edge_detection(image):
    """
    Apply Sobel edge detection to a grayscale image.
    
    Args:
        image: 2D list/array representing a grayscale image
               with values in range [0, 255]
    
    Returns:
        Edge magnitude image as 2D list with integer values (0-255),
        or -1 if input is invalid
    """
    horizontal = np.array([[-1,0,1], [-2,0,2], [-1,0,1]])
    vertical = np.array([[-1,-2,-1], [0,0,0], [1,2,1]])
# try:
    image = np.asarray(image)
    if np.max(image) > 255:
        return -1
    h,w = image.shape
    result = np.ones((h-2,w-2))
    if h < 3 or w < 3:
        return -1
    for vidx in range(0, h-2, 1):
        for hidx in range(0, w-2, 1):
            cropped = image[vidx:vidx+3, hidx:hidx+3]
            gx = np.sum(cropped*horizontal)
            gy = np.sum(cropped*vertical)
            g = np.sqrt(gx**2 + gy**2)
            result[vidx, hidx] = g
    max_val = np.max(result)
    if max_val > 255:
        result *= 255/np.max(result)
    result[np.isnan(result)] = 0
    return result.tolist()
# except Exception as e:
#     print(e)
#     return -1