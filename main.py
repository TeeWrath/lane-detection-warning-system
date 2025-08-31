import cv2
import numpy as np

def canny_edge_detection(image):
    """Applies the Canny edge detection algorithm."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    # Adjusted thresholds for a good balance between detail and noise
    edges = cv2.Canny(blur, 50, 150)
    return edges

def region_of_interest(image):
    """Applies a triangular mask to the image to focus on the lane area."""
    height, width = image.shape[:2]
    # Defines a triangular region of interest. The points can be tuned.
    polygons = np.array([[
        (50, height),
        (width - 50, height),
        (int(width * 0.5), int(height * 0.6)) # Apex of the triangle is at the center
    ]], dtype=np.int32)
    mask = np.zeros_like(image)
    cv2.fillPoly(mask, polygons, 255)
    masked_image = cv2.bitwise_and(image, mask)
    return masked_image

def make_coordinates(image, line_parameters):
    """Calculates the start and end coordinates for a line given its slope and intercept."""
    if line_parameters is None:
        return None
    slope, intercept = line_parameters
    y1 = image.shape[0]  # Bottom of the image
    y2 = int(y1 * 0.6)   # Top of the region of interest
    # Ensure the slope is not zero to avoid division by zero error
    if abs(slope) < 1e-6: # Check for near-zero slope
        return None
    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)
    return np.array([x1, y1, x2, y2])

def average_slope_intercept(image, lines):
    """
    Averages the detected line segments to find a single line for the left and right lanes.
    """
    left_fit = []
    right_fit = []
    if lines is None:
        return None, None

    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        parameters = np.polyfit((x1, x2), (y1, y2), 1)
        slope = parameters[0]
        intercept = parameters[1]

        # Left lane lines have a negative slope, right lane lines have a positive slope.
        # Filter out near-horizontal lines by checking if the absolute slope is > 0.5
        if slope < -0.5:
            left_fit.append((slope, intercept))
        elif slope > 0.5:
            right_fit.append((slope, intercept))

    left_line = None
    right_line = None

    if left_fit:
        left_fit_average = np.average(left_fit, axis=0)
        left_line = make_coordinates(image, left_fit_average)

    if right_fit:
        right_fit_average = np.average(right_fit, axis=0)
        right_line = make_coordinates(image, right_fit_average)

    return left_line, right_line

def display_lines(image, lines):
    """Draws the final averaged lines on a black image."""
    line_image = np.zeros_like(image)
    if lines is not None:
        for line in lines:
            if line is not None:
                x1, y1, x2, y2 = line
                cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 10)
    return line_image

def display_drift_warning(image, left_line, right_line):
    """
    Calculates lane drift, returns a status string for the terminal,
    and displays a generic visual warning on the image as requested.
    """
    if left_line is None or right_line is None:
        return image, "N/A" # Return if lanes aren't fully detected

    height, width, _ = image.shape

    # Using polyfit to get the line parameters from the final coordinates
    left_params = np.polyfit((left_line[0], left_line[2]), (left_line[1], left_line[3]), 1)
    right_params = np.polyfit((right_line[0], right_line[2]), (right_line[1], right_line[3]), 1)

    # Calculate the x-intercept at the bottom of the frame
    y_eval = height
    x_left_bottom = (y_eval - left_params[1]) / left_params[0]
    x_right_bottom = (y_eval - right_params[1]) / right_params[0]

    lane_center = (x_left_bottom + x_right_bottom) / 2.0
    car_center = width / 2.0

    drift_threshold = 50  # pixels; as specified in the example
    offset = car_center - lane_center
    
    # Determine detailed drift status for terminal output
    drift_status = f"Centered ({offset:.2f} px)"
    if offset < -drift_threshold:
        drift_status = f"Drifting RIGHT ({offset:.2f} px)"
    elif offset > drift_threshold:
        drift_status = f"Drifting LEFT ({offset:.2f} px)"

    # Display the generic warning on the screen, exactly like the requested style
    if abs(offset) > drift_threshold:
        warning_text = "WARNING: LANE DRIFT"
        cv2.putText(image, warning_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
        
    return image, drift_status

def lane_detection(video_path):
    """Main function to process the video and detect lane departure."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file at {video_path}")
        return

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("End of video or could not read frame.")
            break

        frame_count += 1
        
        original_shape = frame.shape
        frame = cv2.resize(frame, (960, 540))
        resized_shape = frame.shape

        print(f"\n--- Frame #{frame_count} ---")
        print(f"Frame Size (Original -> Resized): {original_shape} -> {resized_shape}")

        # 1. Canny Edge Detection
        canny_edges = canny_edge_detection(frame)
        
        # 2. Define Region of Interest
        cropped_edges = region_of_interest(canny_edges)
        
        edge_pixel_count = np.count_nonzero(cropped_edges)
        print(f"    Edge Pixels (in ROI): {edge_pixel_count}")

        # Show the intermediate Canny + ROI result in a separate window
        cv2.imshow("Canny Edges + ROI", cropped_edges)
        
        # 3. Hough Transform Line Detection
        lines = cv2.HoughLinesP(
            cropped_edges, rho=2, theta=np.pi/180, threshold=100,
            minLineLength=40, maxLineGap=5
        )

        if lines is not None:
            print(f"    Hough Segments Detected: {len(lines)}")
        else:
            print("    Hough Segments Detected: 0")

        # 4. Average and Extrapolate lines
        left_line, right_line = average_slope_intercept(frame, lines)
        
        # 5. Draw the final lines
        line_image = display_lines(frame, [left_line, right_line])
        
        # 6. Combine lines with the original frame
        combo_image = cv2.addWeighted(frame, 0.8, line_image, 1, 1)
        
        # 7. Add drift warning
        final_image, drift_status = display_drift_warning(combo_image, left_line, right_line)
        print(f"    Drift Status: {drift_status}")

        # Show the final result
        cv2.imshow("Lane Departure Warning System", final_image)

        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\nProcessing finished.")

# --- SCRIPT EXECUTION ---
video_file_to_process = "video.mp4"
lane_detection(video_file_to_process)

