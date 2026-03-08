import argparse
import matplotlib.pyplot as plt
import numpy as np
import torch

# Create an argument parser
parser = argparse.ArgumentParser(description='Visualize 3D histograms.')

# Add arguments
parser.add_argument('-f', '--histograms', default='histograms.pt', type=str, help='The histograms file.')
parser.add_argument('-t', '--threshold', default=0.1, type=float, help='Visualization threshold in fraction of max.')
parser.add_argument('-o', '--object', action='store_true', help='Show the object histogram.')
parser.add_argument('-n', '--not_object', action='store_true', help='Show the not-object histogram.')

# Parse arguments
args = parser.parse_args()

data = torch.load(args.histograms)

if args.not_object:
    hist=data['not_object_hist']
elif args.object:
    hist=data['object_hist']
else:
    hist=data['object_hist']

bins=hist.shape[0]
threshold=args.threshold

# Normalize the histogram for better visualization
hist_normalized = torch.sqrt(hist / torch.max(hist))

mask = hist_normalized > threshold

# Create a 3D grid of coordinates (x, y, z)
x, y, z = np.mgrid[0:bins, 0:bins, 0:bins]

# Convert the histogram to RGB colors
colors = np.zeros((bins, bins, bins, 3))
colors[..., 0] = x / bins
colors[..., 1] = y / bins
colors[..., 2] = z / bins

# Convert the histogram to alphas (transparency values)
alphas = hist_normalized

# Combine colors and alphas to RGBA colors
colors_rgba = np.concatenate([colors, alphas[..., None]], axis=-1)

# Apply the mask to the coordinates and colors
x_masked = x[mask]
y_masked = y[mask]
z_masked = z[mask]
colors_rgba_masked = colors_rgba[mask]

marker_sizes = hist_normalized[mask]*100

# Create a 3D scatter plot
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(x_masked, y_masked, z_masked, c=colors_rgba_masked,edgecolors='none',s=marker_sizes)

# Set the view range
ax.set_xlim([0, bins])
ax.set_ylim([0, bins])
ax.set_zlim([0, bins])

# Set the labels for the axes
ax.set_xlabel('R')
ax.set_ylabel('G')
ax.set_zlabel('B')

# Create a function to format the tick values
def format_ticks(value, _):
    return '{:.0f}'.format(value * 255 / bins)

# Set the tick formatter
ax.xaxis.set_major_formatter(plt.FuncFormatter(format_ticks))
ax.yaxis.set_major_formatter(plt.FuncFormatter(format_ticks))
ax.zaxis.set_major_formatter(plt.FuncFormatter(format_ticks))

plt.show()
