# Copyright 2007 Zachary Pincus
# This file is part of CellTool.
#
# CellTool is free software; you can redistribute it and/or modify
# it under the terms of version 2 of the GNU General Public License as
# published by the Free Software Foundation.

"""Tools to read and write numpy arrays from and to image files.

Image files store their pixels in raster order, so every general-purpose python
imaging library hands back arrays indexed as (row, column) -- that is, (y, x).
Celltool, on the other hand, works in (x, y) order throughout: see for instance
the 'size' arguments of celltool.contour.contour_tools, which are documented as
(x-pixels, y-pixels) and are handed straight to scipy.ndimage as output shapes.

This module is the sole translation point between the two conventions. Arrays
are transposed as they are read and transposed back as they are written, so the
rest of celltool sees nothing but (x, y) arrays, and files on disk keep the
orientation they were authored with.
"""

import imageio.v3 as iio
import numpy
from . import warn_tools


def _swap_xy(array):
    """Exchange the first two axes of a 2-D or 3-D image array.

    This converts (y, x) raster order to celltool's (x, y) order; since swapping
    a pair of axes is its own inverse, it converts back again just as well.
    """
    if array.ndim == 2:
        return array.T
    elif array.ndim == 3:
        # only the first two axes are spatial; the last indexes the channel
        return array.transpose(1, 0, 2)
    raise ValueError('Image arrays must be 2- or 3-dimensional, not %d-dimensional.' % array.ndim)


def _drop_alpha(array):
    """Discard an alpha channel if present, and flatten single-channel images to 2-D."""
    if array.ndim != 3:
        return array
    if array.shape[2] in (2, 4):
        # greyscale-plus-alpha or RGB-plus-alpha
        array = array[:, :, :-1]
    if array.shape[2] == 1:
        array = array[:, :, 0]
    return array


def read_grayscale_array_from_image_file(filename, warn = True):
    """Read an image from disk into a 2-D grayscale array, converting from color if necessary.

    If 'warn' is True, issue a warning when arrays are converted from color to grayscale.
    """
    image_array = _drop_alpha(_swap_xy(numpy.asarray(iio.imread(str(filename)))))
    if len(image_array.shape) == 3:
        image_array = make_grayscale_array(image_array)
        if warn:
            warn_tools.warn('Image %s converted from RGB to grayscale: intensity values have been scaled and combined.'%filename)
    return image_array

def write_array_as_image_file(array, filename):
    """Write a 2-D (x, y) or 3-D (x, y, channel) array out to an image file.

    The file format is chosen from the extension of 'filename'; celltool uses
    PNG and TIFF. Note that the array comes first, as with the freeimage.write
    that this function replaced.
    """
    array = _swap_xy(numpy.asarray(array))
    # the transpose above leaves the array non-contiguous, which not every
    # imageio backend is prepared to deal with
    iio.imwrite(str(filename), numpy.ascontiguousarray(array))

def is_image_file(filename):
    """Return True if the named file can be read as an image, and False otherwise.

    This is used to sort a mixed list of files into images and non-images, so a
    negative result is a perfectly ordinary outcome rather than an error. The
    exceptions raised for unreadable files vary by backend (OSError for an
    unrecognized format, but ValueError and others besides), hence the broad
    catch.
    """
    try:
        iio.improps(str(filename))
    except Exception:
        return False
    return True

def make_grayscale_array(array):
    """Giiven an array of shape (x,y,3) where the last dimension indexes the
    (r,g,b) pixel value, return a (x,y) grayscale array, where intensity is
    calculated with the ITU-R BT 709 luma transform:
            intensity = 0.2126r + 0.7152g + 0.0722b
    """
    dtype = array.dtype
    new_array = numpy.round((array * [0.2126, 0.7152, 0.0722]).sum(axis = 2))
    return new_array.astype(dtype)
