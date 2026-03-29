import numpy as np
import matplotlib.pyplot as plt
import matplotlib.widgets as widgets
from scipy import ndimage
from PIL import Image
import sys

class VisualCollimator:
    def __init__(self, image_path, pixel_scale=3.76):
        self.image_path = image_path
        self.pixel_scale = pixel_scale  # microns per pixel (default ASI1600)
        
        # Load and Pre-process image immediately
        try:
            self.load_and_process_image()
        except FileNotFoundError:
            print(f"Error: Could not find image file at '{image_path}'")
            sys.exit(1)
            
        # Initialize GUI components
        self.fig, self.ax = plt.subplots(figsize=(10, 8))
        self.ax.set_title(f"Skywave-Style Collimation Target: {image_path}")
        self.ax.axis('off')

    def load_and_process_image(self):
        """Loads image, converts to grayscale, and thresholds noise."""
        img = Image.open(self.image_path).convert('L') # Grayscale
        self.data = np.array(img).astype(float)
        
        # Remove background (median-based thresholding)
        self.data -= np.median(self.data)
        # Only keep pixels brighter than 20% of the maximum
        self.data[self.data < self.data.max() * 0.2] = 0
        
        # --- The Core Analysis Logic ---
        # 1. Geometric Center (Perfect Center)
        #mask = self.data > 0
        mask = (self.data > 0).astype(int)
        slices = ndimage.find_objects(mask)[0]
        self.cy_geo = (slices[0].start + slices[0].stop) / 2
        self.cx_geo = (slices[1].start + slices[1].stop) / 2
        
        # 2. Centroid (Where the light actually is)
        self.cy_mass, self.cx_mass = ndimage.center_of_mass(self.data)
        
        # 3. Calculate Error Magnitude
        self.shift_x = self.cx_mass - self.cx_geo
        self.shift_y = self.cy_mass - self.cy_geo
        self.error_pixels = np.sqrt(self.shift_x**2 + self.shift_y**2)
        
    def show_analysis(self):
        """Draws the donut and the target overlays."""
        # Draw the base image (use magma to see donut details)
        self.ax.imshow(self.data, cmap='magma', origin='upper')
        
        # --- Add Overlays ---
        # 1. The 'Geometric Center' (Perfect alignment target)
        self.ax.plot(self.cx_geo, self.cy_geo, 'gx', markersize=15, markeredgewidth=2, label='Perfect Center')
        
        # 2. The 'Centroid' (Where your lens is actually focused)
        self.ax.plot(self.cx_mass, self.cy_mass, 'ro', markersize=8, label='Actual Centroid')
        
        # 3. Draw a line connecting them (Collimation Vector)
        self.ax.plot([self.cx_geo, self.cx_mass], [self.cy_geo, self.cy_mass], 'y-', alpha=0.5)
        
        # 4. Add the 'Report' text
        report_text = (
            f"Collimation Shift: {self.error_pixels:.2f} pixels\n"
            f"Physical Error: ~{self.error_pixels * self.pixel_scale:.1f} microns\n"
            f"Status: {self.get_status_text()}"
        )
        # Position the text block in the top-left
        self.ax.text(0.02, 0.98, report_text, transform=self.ax.transAxes,
                     fontsize=12, verticalalignment='top', color='white',
                     bbox=dict(facecolor='black', alpha=0.6, boxstyle='round,pad=0.5'))
        
        # Add legend
        self.ax.legend(loc='upper right', facecolor='black', edgecolor='white', labelcolor='white')
        
        plt.tight_layout()
        plt.show()

    def get_status_text(self):
        """Returns a simple collimation quality status."""
        if self.error_pixels < 1.0:
            return "EXCELLENT (Diffraction Limited)"
        elif self.error_pixels < 3.0:
            return "GOOD (Acceptable)"
        else:
            return "POOR (Adjustment Needed)"

# --- EXECUTION ---
if __name__ == "__main__":
    # 1. SAVE AN IMAGE: Make sure you have a star image named 'star.png'
    # in this exact folder. You can use the simulator script from before to generate one!
    
    # 2. RUN:
    print("Starting Visual Collimator...")
    app = VisualCollimator(image_path='star-three.png')
    #app = VisualCollimator(image_path='star-two.png')
    #app = VisualCollimator(image_path='star.png')
    app.show_analysis()
