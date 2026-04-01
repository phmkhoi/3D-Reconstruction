import cv2

def get_features(img):
    sift = cv2.SIFT_create()
    return sift.detectAndCompute(img, None)

def match_features(des1, des2):
    flann = cv2.FlannBasedMatcher(
        dict(algorithm=1, trees=5),
        dict(checks=50)
    )
    matches = flann.knnMatch(des1, des2, k=2)
    return [m for m, n in matches if m.distance < 0.75 * n.distance]