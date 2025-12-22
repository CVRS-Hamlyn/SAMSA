from PySide6.QtWidgets import QMainWindow, QWidget, QHBoxLayout, QApplication
from PySide6.QtCore import Qt
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
import torch
import numpy as np
from PIL import Image


class ImageViewer(QMainWindow):
    def __init__(self, rgb_image, hsi_image):
        super().__init__()
        self.rgb_image = rgb_image
        self.hsi_image = hsi_image
        
        # Main widget and layout
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QHBoxLayout(main_widget)
        
        # Create image displays
        self.rgb_canvas = self.create_image_canvas(rgb_image)
        self.spectrum_fig, self.spectrum_ax = plt.subplots()
        self.spectrum_canvas = FigureCanvasQTAgg(self.spectrum_fig)
        
        # Layout setup
        layout.addWidget(self.rgb_canvas)
        layout.addWidget(self.spectrum_canvas)
        
        # Connect click event
        self.rgb_canvas.mpl_connect('button_press_event', self.on_click)
        
    def create_image_canvas(self, image):
        fig, ax = plt.subplots()
        ax.imshow(image)
        ax.axis('off')
        canvas = FigureCanvasQTAgg(fig)
        return canvas
        
    def on_click(self, event):
        if event.inaxes:
            x, y = int(event.xdata), int(event.ydata)
            spectrum = self.hsi_image[:, y, x]
            
            self.spectrum_ax.clear()
            self.spectrum_ax.plot(spectrum)
            self.spectrum_ax.set_title(f'Spectrum at ({x}, {y})')
            self.spectrum_canvas.draw()


if __name__ == "__main__":
    app = QApplication([])
    # rgb_image = Image.open("/home/tay/Documents/datasets/npj_database/collated/043-02/psuedo_rgb.png")
    # hsi_image = torch.load("/home/tay/Documents/datasets/npj_database/collated/043-02/x.pt", weights_only=True).numpy()
    rgb_image = Image.open("/home/tay/Documents/datasets/Registered data/collated/HS046/Field02/psuedo_rgb.png")
    hsi_image = torch.load("/home/tay/Documents/datasets/Registered data/collated/HS046/Field02/x.pt", weights_only=True).numpy()
    viewer = ImageViewer(rgb_image, hsi_image)
    viewer.show()
    app.exec()
