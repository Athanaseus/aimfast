import argparse
import json
import logging
import os
import random
import string
import sys
import tempfile
import time
import warnings
from collections import OrderedDict
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy
import Tigger
from astropy import units as u
from astropy.coordinates import Angle, SkyCoord
from astropy.io import fits as fitsio
from astropy.table import Table
from astropy.wcs import WCS
from astropy.wcs.utils import wcs_to_celestial_frame
from bokeh.io import export_svgs
from bokeh.layouts import column, grid, gridplot, row
from bokeh.models import (
    CheckboxGroup,
    Circle,
    ColorBar,
    ColumnDataSource,
    CustomJS,
    HoverTool,
    LinearAxis,
    LinearColorMapper,
    LogColorMapper,
    LogTicker,
    LogAxis,
    LogScale,
    Range1d,
    Span,
    TabPanel,
    Tabs,
)
from bokeh.models.widgets import DataTable, Div, PreText, TableColumn
from bokeh.plotting import figure, output_file, save, show
from bokeh.palettes import Greys256, RdBu11
from bokeh.transform import transform
from regions import Regions
from scipy import stats
from scipy.interpolate import interp1d
from scipy.ndimage import measurements as measure
from scipy.stats import linregress
from sklearn.metrics import mean_squared_error, r2_score
from Tigger.Coordinates import angular_dist_pos_angle
from Tigger.Models import ModelClasses, SkyModel

import aimfast
from aimfast.auxiliary import (
    aegean,
    bdsf,
    breizorro,
    dec2deg,
    deg2arcsec,
    deg2dec,
    deg2ra,
    deg2rad,
    get_online_catalog,
    get_subimage,
    ra2deg,
    rad2arcsec,
    rad2deg,
    unwrap,
)

# Get version
try:
    from importlib.metadata import version

    _version = version("aimfast")
except Exception:
    _version = "dev"

# Unit multipleirs for plotting
FLUX_UNIT_SCALER = {
    "jansky": [1e0, "Jy"],
    "milli": [1e3, "mJy"],
    "micro": [1e6, "\u03bcJy"],
    "nano": [1e9, "nJy"],
}


POSITION_UNIT_SCALER = {
    "deg": [1e0, "deg"],
    "arcmin": [60.0, "`"],
    "arcsec": [3600.0, "``"],
}

# Backgound color for plots
BG_COLOR = "rgb(229,229,229)"
# Highlighters
R = "\033[31m"  # red
W = "\033[0m"  # white (normal)
HEADER = "\033[95m"
OKBLUE = "\033[94m"
OKGREEN = "\033[92m"
WARNING = "\033[93m"
FAIL = "\033[91m"
ENDC = "\033[0m"
BOLD = "\033[1m"
UNDERLINE = "\033[4m"

# Decimal places
DECIMALS = 2


def create_logger():
    """Create a console logger"""
    log = logging.getLogger(__name__)
    cfmt = logging.Formatter(("%(name)s - %(asctime)s %(levelname)s - %(message)s"))
    log.setLevel(logging.DEBUG)
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(cfmt)
    log.addHandler(console)
    return log


LOGGER = create_logger()


def generate_default_config(configfile):
    """Generate default config file for running source finders.

    Parameters
    ----------
    configfile : str
        Path where the config file should be written

    Returns
    -------
    None
        Copies the default source_finder.yml to the specified path
    """
    from shutil import copyfile

    LOGGER.info(f"Getting parameter file: {configfile}")
    # Check if already exists
    if os.path.exists(configfile):
        LOGGER.warning(f"Config file already exists: {configfile}")
        return
    aim_path = os.path.dirname(os.path.dirname(os.path.abspath(aimfast.__file__)))
    copyfile(f"{aim_path}/aimfast/source_finder.yml", configfile)


def get_aimfast_data(filename="fidelity_results.json", dir="."):
    """Extract data from the json data file.

    Parameters
    ----------
    filename : str, optional
        Name of the json file. Default is 'fidelity_results.json'
    dir : str, optional
        Directory containing the json file. Default is current directory

    Returns
    -------
    dict
        Dictionary containing the data from the json file

    Raises
    ------
    FileNotFoundError
        If the json file does not exist
    json.JSONDecodeError
        If the file is not valid JSON
    """
    filepath = f"{dir}/{filename}"
    LOGGER.info("Extracting data from the json data file")
    with open(filepath) as f:
        data = json.load(f)
        return data


def json_dump(data_dict, filename="fidelity_results.json"):
    """Dumps the computed dictionary results into a json file.

    Parameters
    ----------
    data_dict : dict
        Dictionary with output results to save.
    filename : str
        Name of file json file where fidelity results will be dumped.
        Default is 'fidelity_results.json' in the current directory.

    Note1
    ----
    If the fidelity_results.json file exists, it will be append, and only
    repeated image assessments will be replaced.

    """
    if not filename.endswith(".json"):
        filename = f"{filename}.json"
    LOGGER.info(f"Dumping results into the '{filename}' file")
    try:
        # Extract data from the json data file
        with open(filename) as data_file:
            data_existing = json.load(data_file)
            data_existing.update(data_dict)
            data = data_existing
    except IOError:
        data = data_dict
    if data:

        def _json_default(obj):
            if isinstance(obj, np.generic):
                return obj.item()
            raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

        with open(filename, "w") as f:
            json.dump(data, f, default=_json_default)


def fitsInfo(fitsname=None):
    """Get fits header info.

    Parameters
    ----------
    fitsname : fits file
        Restored image (cube)

    Returns
    -------
    fitsinfo : dict
        Dictionary of fits information
        e.g. {'wcs': wcs, 'ra': ra, 'dec': dec,
        'dra': dra, 'ddec': ddec, 'raPix': raPix,
        'decPix': decPix,  'b_size': beam_size,
        'numPix': numPix, 'centre': centre,
        'skyArea': skyArea}

    """
    hdu = fitsio.open(fitsname)
    hdr = hdu[0].header
    ra = hdr["CRVAL1"]
    dra = abs(hdr["CDELT1"])
    raPix = hdr["CRPIX1"]
    dec = hdr["CRVAL2"]
    ddec = abs(hdr["CDELT2"])
    decPix = hdr["CRPIX2"]
    wcs = WCS(hdr)
    numPix = hdr["NAXIS1"]
    try:
        beam_size = (hdr["BMAJ"], hdr["BMIN"], hdr["BPA"])
    except:
        beam_size = None
    try:
        # CRVAL1/2 are in the image's own native WCS frame, for a
        # Galactic-projected image (GLON-SIN/GLAT-SIN) that's (l, b), not
        # RA/Dec. Every caller of "centre" treats it as genuine ICRS
        centre_native = SkyCoord(
            hdr["CRVAL1"], hdr["CRVAL2"], unit="deg", frame=wcs_to_celestial_frame(wcs)
        ).icrs
        centre = (centre_native.ra.deg, centre_native.dec.deg)
    except:
        centre = None
    try:
        freq0 = None
        for i in range(1, hdr["NAXIS"] + 1):
            if hdr["CTYPE{0:d}".format(i)].startswith("FREQ"):
                freq0 = hdr["CRVAL{0:d}".format(i)]
    except:
        freq0 = None

    skyArea = (numPix * ddec) ** 2
    fitsinfo = {
        "wcs": wcs,
        "ra": ra,
        "dec": dec,
        "dra": dra,
        "ddec": ddec,
        "raPix": raPix,
        "decPix": decPix,
        "b_size": beam_size,
        "numPix": numPix,
        "centre": centre,
        "skyArea": skyArea,
        "freq0": freq0,
    }
    return fitsinfo


def measure_psf(psffile, arcsec_size=20):
    """Measure point spread function after deconvolution.

    Parameters
    ----------
    psfile : fits file
        Point spread function file.
    arcsec_size : float
        Cross section size

    Returns
    -------
    r0 : float
        Average psf size.

    """
    with fitsio.open(psffile) as hdu:
        pp = hdu[0].data.T[:, :, 0, 0]
        secpix = abs(hdu[0].header["CDELT1"] * 3600)
    # Get midpoint and size of cross-sections
    xmid, ymid = measure.maximum_position(pp)
    sz = int(arcsec_size / secpix)
    xsec = pp[xmid - sz : xmid + sz, ymid]
    ysec = pp[xmid, ymid - sz : ymid + sz]

    def fwhm(tsec):
        """Determine the full width half maximum"""
        tmid = len(tsec) / 2.0
        # First minima off the peak, and flatten cross-section outside them
        xmin = measure.minimum_position(tsec[:tmid])[0]
        tsec[:xmin] = tsec[xmin]
        xmin = measure.minimum_position(tsec[tmid:])[0]
        tsec[tmid + xmin :] = tsec[tmid + xmin]
        if tsec[0] > 0.5 or tsec[-1] > 0.5:
            LOGGER.info(f"PSF FWHM over {arcsec_size * 2:.2f} arcsec")
            return arcsec_size, arcsec_size
        x1 = interp1d(tsec[:tmid], range(tmid))(0.5)
        x2 = interp1d(1 - tsec[tmid:], range(tmid, len(tsec)))(0.5)
        return x1, x2

    ix0, ix1 = fwhm(xsec)
    iy0, iy1 = fwhm(ysec)
    rx, ry = (ix1 - ix0) * secpix, (iy1 - iy0) * secpix
    r0 = (rx + ry) / 2.0
    return r0


def get_box(wcs, radec, w):
    """Get box of width w around source coordinates radec.

    Parameters
    ----------
    radec : tuple
        RA and DEC in degrees.
    w : int
        Width of box.
    wcs : atropy.wcs instance
        World Coordinate System.

    Returns
    -------
    box : tuple
        A box centred at radec.

    """
    radec_pix = SkyCoord(*radec, unit="deg").to_pixel(wcs)
    raPix, decPix = radec_pix[0], radec_pix[1]
    raPix = int(raPix)
    decPix = int(decPix)
    box = (
        slice(decPix - int(w / 2), decPix + int(w / 2)),
        slice(raPix - int(w / 2), raPix + int(w / 2)),
    )
    return box


def noise_sigma(noise_image):
    """Determines the noise sigma level in a dirty image with no source

    Parameters
    ----------
    noise_image : file
        Noise image (cube).

    Returns
    -------
    noise_std : float
        Noise image standard deviation

    """
    # Read the simulated noise image
    dirty_noise_hdu = fitsio.open(noise_image)
    # Get the header data unit for the simulated noise
    dirty_noise_data = dirty_noise_hdu[0].data
    # Get the noise sigma
    noise_std = dirty_noise_data.std()
    return noise_std


def _get_ra_dec_range(area, phase_centre):
    """Get RA and DEC range from area of observations and phase centre"""
    ra = phase_centre[0]
    dec = phase_centre[1]
    d_ra = np.sqrt(area) / 2.0
    d_dec = np.sqrt(area) / 2.0
    ra_range = [ra - d_ra, ra + d_ra]
    dec_range = [dec - d_dec, dec + d_dec]
    return ra_range, dec_range


def _source_angular_dist_pos_angle(src1, src2):
    """Computes the angular distance between the two points on a sphere, and
    the position angle (North through East) of the direction from 1 to 2."""
    ra1, dec1 = src1.pos.ra, src1.pos.dec
    ra2, dec2 = src2.pos.ra, src2.pos.dec
    return angular_dist_pos_angle(ra1, dec1, ra2, dec2)


def _get_phase_centre(model):
    """Compute the phase centre of observation"""
    # Get all sources in the model
    model_sources = model.sources
    # Get source Ra and Dec coordinates
    RA = [rad2deg(src.pos.ra) for src in model_sources]
    DEC = [rad2deg(src.pos.dec) for src in model_sources]
    xc = np.sum(RA) / len(RA)
    yc = np.sum(DEC) / len(DEC)
    return (xc, yc)


def _get_random_pixel_coord(num, sky_area, phase_centre=[0.0, -30.0]):
    """Provides random pixel coordinates

    Parameters
    ----------
    num: int
        Number of data points
    sky: float
        Sky area to extract random points
        Phase tracking centre of the telescope during observation [ra0,dec0]
    phase_centre: list
        Phase centre in degrees

    Returns
    -------
    COORDs: list
        List of coordinates
    """
    ra_range, dec_range = _get_ra_dec_range(sky_area, phase_centre)
    COORDs = []
    for i in range(num):
        current = []
        # add another number to the current list
        current.append(random.uniform(ra_range[0], ra_range[1]))
        current.append(random.uniform(dec_range[0], dec_range[1]))
        # convert current list into a tuple and add to resulting list
        COORDs.append(tuple(current))
    random.shuffle(COORDs)
    return COORDs


def _image_phase_centre(restored_image):
    """Get the phase centre from a restored FITS image in degrees."""
    if not restored_image:
        return None
    try:
        return fitsInfo(restored_image)["centre"]
    except Exception:
        return None


def _render_restored_image_png(restored_image, output_name=None):
    """Render a compact PNG preview of a restored FITS image."""
    if not restored_image:
        return None

    try:
        import matplotlib.pyplot as plt
        from io import BytesIO
        import base64
    except Exception:
        LOGGER.warning("Matplotlib is unavailable; using the restored FITS image directly.")
        return None

    with fitsio.open(restored_image) as hdul:
        img_data = hdul[0].data

    while img_data.ndim > 2:
        img_data = img_data[0]

    img_data = np.asarray(img_data, dtype=np.float32)
    img_data = np.nan_to_num(img_data, nan=0.0, posinf=0.0, neginf=0.0)
    img_data_min = np.min(img_data)
    img_data_positive = img_data - img_data_min + 1e-10
    img_data_log = np.log10(img_data_positive)
    img_vmin, img_vmax = np.nanpercentile(img_data_log, [1, 99])
    img_normalized = (img_data_log - img_vmin) / (img_vmax - img_vmin + 1e-10)
    img_normalized = np.clip(img_normalized, 0, 1)

    buffer = BytesIO()
    plt.imsave(buffer, img_normalized, cmap="Greys256", origin="upper", format="png")
    plt.close()
    png_bytes = buffer.getvalue()
    if output_name:
        with open(output_name, "wb") as png_file:
            png_file.write(png_bytes)
    return f"data:image/png;base64,{base64.b64encode(png_bytes).decode('ascii')}"


def get_image_products(images, mask):
    """Get a product of images with a mask

    Parameters
    ----------
    images: list
        List of fits images to get product
    mask: str
        Mask to multiply the images

    Returns
    -------
    prod_images: list
        List of resulting fits images
    """
    LOGGER.info("Computing product...")
    prod_images = []
    msk = fitsio.open(mask)
    msk_data = msk[0].data
    for img in images:
        outname = img.replace(".fits", ".prod.fits")
        im = fitsio.open(img)
        img_data = im[0].data
        p_img_data = img_data * msk_data
        LOGGER.info("Writing output images")
        if os.path.exists(outname):
            LOGGER.warning("Output image exists")
            sys.exit(1)
        else:
            im[0].data = p_img_data
            im.writeto(outname)
            LOGGER.info(f"New image: {outname}")
        prod_images.append(outname)
    return prod_images


def residual_image_stats(
    fitsname, test_normality=None, data_range=None, threshold=None, chans=None, mask=None
):
    """Gets statistcal properties of a residual image.

    Parameters
    ----------
    fitsname : file
        Residual image (cube).
    test_normality : str
        Perform normality testing using either `shapiro` or `normaltest`.
    data_range : int, optional
        Range of data to perform normality testing.
    threshold : float, optional
        Cut-off threshold to select channels in a cube
    chans : str, optional
        Channels to compute stats (e.g. 1;0~50;100~200)
    mask : file
        Fits mask to get stats in image

    Returns
    -------
    props : dict
        Dictionary of stats properties.
        e.g. {'MEAN': 0.0, 'STDDev': 0.1, 'RMS': 0.1,
              'SKEW': 0.2, 'KURT': 0.3, 'MAD': 0.4,
              'MAX': 0.7, 'SUM_NEG': -0.1}

    Notes
    -----
    If normality_test=True, dictionary of stats props becomes \
    e.g. {'MEAN': 0.0, 'STDDev': 0.1, 'SKEW': 0.2, 'KURT': 0.3, \
          'MAD': 0.4, 'RMS': 0.5, 'SUM_NEG': -0.1, 'MAX': 0.7, \
          'NORM': (123.3,0.012)} \
    whereby the first element is the statistics (or average if data_range specified) \
    of the datasets and second element is the p-value.

    """
    # Open the residual image
    residual_hdu = fitsio.open(fitsname)
    # Get the header data unit for the residual rms
    residual_data = residual_hdu[0].data
    # Get residual data
    # In case the first two axes are swapped
    data = residual_data[0] if residual_data.shape[0] == 1 else residual_data[1]
    if chans:
        nchans = []
        chan_ranges = chans.split(";")
        for cr in chan_ranges:
            if "~" in cr:
                c = cr.split("~")
                nchans.extend(range(int(c[0]), int(c[1]) + 1))
            else:
                nchans.append(int(cr))
        residual_data = data[nchans]
        data = residual_data
    if threshold:
        nchans = []
        for i in range(data.shape[0]):
            d = data[i][data[i] > float(threshold)]
            if d.shape[0] > 0:
                nchans.append(i)
        residual_data = data[nchans]
        data = residual_data
    if mask:
        import numpy.ma as ma

        mask_hdu = fitsio.open(mask)
        mask_data = mask_hdu[0].data
        residual_data = ma.masked_array(data, mask=mask_data)
        data = residual_data
    residual_data = data

    props = image_stats(residual_data, test_normality=test_normality)

    return props


def image_stats(image_data, test_normality=None, data_range=None):

    img_stats = dict()
    # Get the min value
    LOGGER.info("Computing min ...")
    img_stats["MIN"] = float("{0:.6}".format(image_data.min()))
    LOGGER.info("MIN = {}".format(img_stats["MIN"]))
    # Get the max value
    LOGGER.info("Computing max ...")
    img_stats["MAX"] = float("{0:.6}".format(image_data.max()))
    LOGGER.info("MAX = {}".format(img_stats["MAX"]))
    # Get the mean value
    LOGGER.info("Computing mean ...")
    img_stats["MEAN"] = float("{0:.6}".format(image_data.mean()))
    LOGGER.info("MEAN = {}".format(img_stats["MEAN"]))
    # Get the rms value
    LOGGER.info("Computing root mean square ...")
    img_stats["RMS"] = float("{0:.6f}".format(np.sqrt(np.mean(np.square(image_data)))))
    LOGGER.info("RMS = {}".format(img_stats["RMS"]))
    # Get the sigma value
    LOGGER.info("Computing standard deviation ...")
    img_stats["STDDev"] = float("{0:.6f}".format(image_data.std()))
    LOGGER.info("STDDev = {}".format(img_stats["STDDev"]))
    # Flatten image
    img_data = image_data.flatten()
    # Get the maximum absolute deviation
    LOGGER.info("Computing median absolute deviation ...")
    img_stats["MAD"] = float("{0:.6f}".format(stats.median_abs_deviation(img_data)))
    LOGGER.info("MAD = {}".format(img_stats["MAD"]))
    # Compute the skewness of the residual
    LOGGER.info("Computing skewness ...")
    img_stats["SKEW"] = float("{0:.6f}".format(stats.skew(img_data)))
    LOGGER.info("SKEW = {}".format(img_stats["SKEW"]))
    # Compute the kurtosis of the residual
    LOGGER.info("Computing kurtosis ...")
    img_stats["KURT"] = float("{0:.6f}".format(stats.kurtosis(img_data, fisher=False)))
    LOGGER.info("KURT = {}".format(img_stats["KURT"]))
    # Compute the sum of Negative pixels
    LOGGER.info("Computing sum of negative pixels ...")
    img_stats["SUM_NEG"] = float("{0:.6f}".format(np.sum(img_data[np.where(img_data < 0.0)])))
    LOGGER.info("SUM_NEG = {}".format(img_stats["SUM_NEG"]))
    # Perform normality testing
    if test_normality:
        LOGGER.info("Performing normality test ...")
        norm_props = normality_testing(img_data, test_normality, data_range)
        img_stats.update(norm_props)
        LOGGER.info("NORM = {}".format(img_stats["NORM"]))
    # Return dictionary of results
    return img_stats


def fix_wcs_fits(wcs, dropaxis=2):
    """This removes the degenerated dimensions in APLpy 2.X...
    The input must be the object returned by aplpy.FITSFigure().
    `dropaxis` is the index where to start dropping the axis (by default it assumes the 3rd,4th place).
    """
    temp_wcs = wcs.dropaxis(dropaxis)
    temp_wcs = temp_wcs.dropaxis(dropaxis)
    return temp_wcs


def get_region_stats(fitsname, regions_file):
    """Extract flux densities measurements within the provided region"""
    regions_stats = dict()
    LOGGER.info(f"Reading region file: {regions_file}")
    regions_list = Regions.read(regions_file, format="ds9")
    LOGGER.info(f"Number of regions: {len(regions_list)}")
    image = fitsio.open(fitsname)
    image_data = image[0].data
    fitsinfo = fitsInfo(fitsname)
    wcs = fitsinfo["wcs"]
    beam = fitsinfo["b_size"]
    dra = fitsinfo["dra"]
    beam_area = (beam[0] * beam[1]) / (dra * dra)
    for i, input_region in enumerate(regions_list):
        if hasattr(input_region, "to_pixel"):
            input_region = input_region.to_pixel(fix_wcs_fits(wcs))
        mask = input_region.to_mask().to_image(image_data.shape[-2:])
        data = mask * image_data[0][0]
        # nndata=nndata[~np.isnan(data)]
        nndata = np.flip(data, axis=0)
        nndata = nndata[~np.isnan(nndata)]
        nndata = nndata[nndata != -0.0]
        stats = image_stats(nndata)
        regions_stats[f"region-{i}"] = stats
    return regions_stats


def normality_testing(data, test_normality="normaltest", data_range=None):
    """Performs a normality test on the image data.

    Parameters
    ----------
    data : numpy.array
        Residual residual array. i.e. fitsio.open(fitsname)[0].data
    test_normality : str
        Perform normality testing using either `shapiro` or `normaltest`.
    data_range : int
        Range of data to perform normality testing.

    Returns
    -------
    normality : dict
        dictionary of stats props.
        e.g. {'NORM': (123.3,  0.012)}
        whereby the first element is the statistics
        (or average if data_range specified) of the
        datasets and second element is the p-value.

    """
    norm_res = []
    normality = dict()
    # Get residual image data
    res_data = data
    # Shuffle the data
    random.shuffle(res_data)
    # Normality test
    counter = 0
    # Check size of image data
    if len(res_data) == 0:
        raise ValueError(
            f"{R}No data to compute stats.\nEither threshold too high or all data is masked.{{W}}"
        )
    if data_range:
        for dataset in range(len(res_data) / int(data_range)):
            i = counter
            counter += data_range
            norm_res.append(getattr(stats, test_normality)(res_data[i:counter]))
        # Compute sum of pvalue
        if test_normality == "normaltest":
            sum_statistics = sum([norm.statistic for norm in norm_res])
            sum_pvalues = sum([norm.pvalue for norm in norm_res])
        elif test_normality == "shapiro":
            sum_statistics = sum([norm[0] for norm in norm_res])
            sum_pvalues = sum([norm[1] for norm in norm_res])
        normality["NORM"] = (sum_statistics / dataset, sum_pvalues / dataset)
    else:
        norm_res = getattr(stats, test_normality)(res_data)
        if test_normality == "normaltest":
            statistic = float(norm_res.statistic)
            pvalue = float(norm_res.pvalue)
            normality["NORM"] = (statistic, pvalue)
        elif test_normality == "shapiro":
            normality["NORM"] = norm_res
    return normality


def model_dynamic_range(lsmname, fitsname, beam_size=5, area_factor=2):
    """Gets the dynamic range using model lsm and residual fits.

    Parameters
    ----------
    fitsname : fits file
        Residual image (cube).
    lsmname : lsm.html or .txt file
        Model .lsm.html from pybdsm (or .txt converted tigger file).
    beam_size : float
        Average beam size in arcsec.
    area_factor : float
        Factor to multiply the beam area.

    Returns
    -------
    DR : dict
        DRs - dynamic range values.

    """
    # Open the residual image
    residual_hdu = fitsio.open(fitsname)
    residual_data = residual_hdu[0].data
    # Load model file
    model_lsm = Tigger.load(lsmname)
    # Get detected sources
    model_sources = model_lsm.sources
    # Obtain peak flux source
    peak_flux = None
    try:
        sources_flux = dict(
            [(model_source, model_source.getTag("I_peak")) for model_source in model_sources]
        )
        peak_source_flux = [
            (_model_source, flux)
            for _model_source, flux in sources_flux.items()
            if flux == max(list(sources_flux.values()))
        ][0][0]
        peak_flux = peak_source_flux.getTag("I_peak")
    except TypeError:
        pass
    if not peak_flux:
        # In case no I_peak is not found use the integrated flux
        sources_flux = dict([(model_source, model_source.flux.I) for model_source in model_sources])
        peak_source_flux = [
            (_model_source, flux)
            for _model_source, flux in sources_flux.items()
            if flux == max(list(sources_flux.values()))
        ][0][0]
        peak_flux = peak_source_flux.flux.I
    # Get astrometry of the source in degrees
    RA = rad2deg(peak_source_flux.pos.ra)
    DEC = rad2deg(peak_source_flux.pos.dec)
    # Get source region and slice
    width = int(beam_size * area_factor)
    imslice = get_box(fitsInfo(fitsname)["wcs"], (RA, DEC), width)
    source_res_area = np.array(residual_data[0, 0, :, :][imslice])
    min_flux = source_res_area.min()
    local_std = source_res_area.std()
    global_std = residual_data[0, 0, ...].std()
    # Compute dynamic range. Report the position measured at, so DR values from
    # different images can be seen to refer to the same source (or not).
    DR = {
        "deepest_negative": peak_flux / abs(min_flux) * 1e0,
        "local_rms": peak_flux / local_std * 1e0,
        "global_rms": peak_flux / global_std * 1e0,
        "ref_position": (float(RA), float(DEC)),
        "ref_peak_flux": float(peak_flux),
    }
    return DR


def _parse_sky_position(text):
    """Parse 'RA,DEC' into degrees, accepting decimal degrees or sexagesimal.

    Sexagesimal is accepted because -ptc/--centre_coord already uses it, so a user
    reaching for the same format here should not hit a parse error:
        "355.2791,0.3096"          decimal degrees
        "23:41:07,+00:18:34"       RA hh:mm:ss, Dec dd:mm:ss
    """
    if not text:
        return None
    parts = [p.strip() for p in str(text).split(",")]
    if len(parts) != 2:
        raise ValueError(
            f"--reference-position expects 'RA,DEC', got {text!r}"
        )
    ra_str, dec_str = parts
    try:
        if ":" in ra_str or ":" in dec_str:
            return (float(ra2deg(ra_str)), float(dec2deg(dec_str)))
        return (float(ra_str), float(dec_str))
    except (ValueError, IndexError) as err:
        raise ValueError(
            f"--reference-position could not parse {text!r}: expected decimal degrees "
            f"('355.2791,0.3096') or sexagesimal ('23:41:07,+00:18:34') - {err}"
        )


def _warn_on_mismatched_dr_positions(output_dict, tolerance_arcsec=1.0):
    """Warn if dynamic ranges in a results dict were measured at different sky positions.

    DR values are only comparable when measured at the same place. Because each image
    picks its own peak by default, anything that changes which source is brightest -
    peeling, subtraction, a bright transient - silently moves the measurement to a
    different source, and the resulting DR values look comparable while referring to
    different objects.
    """
    positions = {
        label: tuple(entry["DR_ref_position"])
        for label, entry in output_dict.items()
        if isinstance(entry, dict) and entry.get("DR_ref_position")
    }
    if len(positions) < 2:
        return
    labels = list(positions)
    ref_label = labels[0]
    ra0, dec0 = positions[ref_label]
    for label in labels[1:]:
        ra, dec = positions[label]
        # small-angle separation is ample for deciding "same source or not"
        dra = (ra - ra0) * np.cos(np.deg2rad((dec + dec0) / 2.0))
        sep = np.hypot(dra, dec - dec0) * 3600.0
        if sep > tolerance_arcsec:
            LOGGER.warning(
                f"{R}Dynamic ranges are not comparable: '{ref_label}' was measured at "
                f"RA={ra0:.6f} DEC={dec0:.6f} but '{label}' at RA={ra:.6f} DEC={dec:.6f} "
                f"({sep:.1f}\" apart, i.e. a different source). Pass "
                f"--reference-position to measure both at the same place.{W}"
            )


def _sky_to_pixel(wcs, position, data, name, label="ref_position"):
    """Pixel (x, y) of a sky position in an image, or raise.

    Never substitutes another position: callers use this where measuring or showing
    somewhere other than the position asked for would silently mislead.
    """
    ra, dec = position
    x, y = wcs.wcs_world2pix(ra, dec, 0)
    ny, nx = data.shape[-2], data.shape[-1]
    if not (np.isfinite(x) and np.isfinite(y)):
        raise ValueError(
            f"{label} ({ra}, {dec}) falls outside {name}: the projection cannot "
            "represent that position"
        )
    x, y = int(round(float(x))), int(round(float(y)))
    if not (0 <= x < nx and 0 <= y < ny):
        raise ValueError(
            f"{label} ({ra}, {dec}) falls outside {name} (pixel {x},{y} vs image {nx}x{ny})"
        )
    if not np.all(np.isfinite(data[..., y, x])):
        raise ValueError(f"{label} ({ra}, {dec}) lands on blanked pixels in {name}")
    return x, y


def image_dynamic_range(fitsname, residual, area_factor=6, ref_position=None):
    """Gets the dynamic range in a restored image.

    Parameters
    ----------
    fitsname : fits file
        Restored image (cube).
    residual : fits file
        Residual image (cube).
    area_factor: int
        Factor to multiply the beam area.

    Returns
    -------
    DR : dict
        DRs - dynamic range values.

    """
    fits_info = fitsInfo(fitsname)
    # Get beam size otherwise use default (~6``).
    beam_default = (0.00151582804885738, 0.00128031965017612, 20.0197348935424)
    beam_deg = fits_info["b_size"] if fits_info["b_size"] else beam_default
    # Open the restored and residual images
    restored_hdu = fitsio.open(fitsname)
    residual_hdu = fitsio.open(residual)
    # Get the header data unit for the peak and residual rms
    restored_data = restored_hdu[0].data
    residual_data = residual_hdu[0].data
    # Locate the reference position the DR is measured at.
    # Default (ref_position=None) is this image's own peak - the historical behaviour.
    # NOTE this is why DR values from two images are not automatically comparable: each
    # image nominates its own reference source, so anything that changes which source is
    # brightest (peeling, subtraction, a bright transient) silently relocates the
    # measurement. Pin ref_position to compare two images at the same sky position.
    if ref_position is None:
        peak_value = np.nanmax(restored_data)
        if not np.isfinite(peak_value):
            raise ValueError(f"{fitsname} contains no finite pixels")
        pix_coord = np.argwhere(restored_data == peak_value)[0]
        peak_flux = abs(float(peak_value))
    else:
        wcs = fits_info["wcs"].celestial if hasattr(fits_info["wcs"], "celestial") else fits_info["wcs"]
        # Raises rather than falling back to this image's own peak: silently measuring
        # somewhere other than the position asked for is exactly the failure this
        # argument exists to prevent.
        x, y = _sky_to_pixel(wcs, ref_position, restored_data, fitsname)
        peak_flux = abs(float(restored_data[..., y, x].max()))
        # np.argwhere returns [stokes, chan, y, x]; match that layout
        pix_coord = np.array([0, 0, y, x])
    nchan = restored_data.shape[1] if restored_data.shape[0] == 1 else restored_data.shape[0]
    # Box of area_factor beams around the reference position.
    # pix_coord is [stokes, chan, y, x]: dec runs along y, ra along x. abs() because
    # CDELT1 is normally negative (RA decreases with increasing x).
    ra_num_pix = abs(round((beam_deg[0] * area_factor) / fits_info["dra"]))
    dec_num_pix = abs(round((beam_deg[1] * area_factor) / fits_info["ddec"]))
    ny, nx = restored_data.shape[-2], restored_data.shape[-1]
    y0 = max(0, int(pix_coord[2] - dec_num_pix // 2))
    y1 = min(ny, int(pix_coord[2] + dec_num_pix // 2) + 1)
    x0 = max(0, int(pix_coord[3] - ra_num_pix // 2))
    x1 = min(nx, int(pix_coord[3] + ra_num_pix // 2) + 1)
    # If image is cube then average along freq axis
    min_flux = 0.0
    for frq_ax in range(nchan):
        # In the case where the 0th and 1st axis of the image are not in order
        # i.e. (0, nchan, x_pix, y_pix)
        if residual_data.shape[0] == 1:
            target_area = residual_data[0, frq_ax, y0:y1, x0:x1]
        else:
            target_area = residual_data[frq_ax, 0, y0:y1, x0:x1]
        min_flux += target_area.min()
        if frq_ax == nchan - 1:
            min_flux = min_flux / float(nchan)
    # Compute dynamic range
    local_std = target_area.std()
    global_std = residual_data[0, 0, ...].std()
    # Compute dynamic range
    # Report where this was measured. Without it, two DR values cannot be compared
    # safely, because there is nothing to show they refer to different sky positions.
    wcs = fits_info["wcs"].celestial if hasattr(fits_info["wcs"], "celestial") else fits_info["wcs"]
    used_ra, used_dec = wcs.wcs_pix2world(pix_coord[3], pix_coord[2], 0)
    DR = {
        "deepest_negative": peak_flux / abs(min_flux) * 1e0,
        "local_rms": peak_flux / local_std * 1e0,
        "global_rms": peak_flux / global_std * 1e0,
        "ref_position": (float(used_ra), float(used_dec)),
        "ref_peak_flux": float(peak_flux),
    }
    return DR


def get_src_scale(source_shape):
    """Get scale measure of the source in arcsec.

    Parameters
    ----------
    source_shape : lsm object
        Source shape object from model

    Returns
    -------
    (scale_out_arc_sec, scale_out_err_arc_sec) : tuple
        Output source scale with error value

    """
    if source_shape:
        shape_out = source_shape.getShape()
        shape_out_err = source_shape.getShapeErr()
        minx = shape_out[0]
        majx = shape_out[1]
        if shape_out_err is not None:
            minx_err = shape_out_err[0]
            majx_err = shape_out_err[1]
        else:
            minx_err = 0.0
            majx_err = 0.0
        if minx > 0 and majx > 0:
            scale_out = np.sqrt(minx * majx)
            scale_out_err = np.sqrt(minx_err * minx_err + majx_err * majx_err)
        elif minx > 0:
            scale_out = minx
            scale_out_err = minx_err
        elif majx > 0:
            scale_out = majx
            scale_out_err = majx_err
        else:
            scale_out = 0
            scale_out_err = 0
    else:
        scale_out = 0
        scale_out_err = 0
    scale_out_arc_sec = rad2arcsec(scale_out)
    scale_out_err_arc_sec = rad2arcsec(scale_out_err)
    return scale_out_arc_sec, scale_out_err_arc_sec


def _resolve_phase_centre(fits_file, model):
    """Try to get the phase centre from a (guessed) reference FITS image,
    falling back to the model's own sources on any failure."""
    if fits_file:
        try:
            return fitsInfo(fits_file)["centre"]
        except Exception:
            pass
    return _get_phase_centre(model)


_KNOWN_CATALOG_EXTENSIONS = (".lsm.html", ".html", ".txt", ".csv", ".tab", ".fits")


def _catalog_display_name(path):
    """Basename of a catalogue path with its extension stripped, for plot
    titles/axis labels/legends. Strips a known extension by suffix match
    rather than splitting on the first dot, since filenames can contain
    other dots."""
    name = os.path.basename(path)
    for ext in _KNOWN_CATALOG_EXTENSIONS:
        if name.endswith(ext):
            return name[: -len(ext)]
    return os.path.splitext(name)[0]


def _weighted_linregress(x, y, xerr=None, yerr=None):
    """Weighted least-squares fit of y = slope*x + intercept.

    Unlike `scipy.stats.linregress`, weights each point by the inverse of
    its combined measurement variance, so precise points anchor the fit
    and noisy/outlier points pull it less. Falls back to an unweighted fit
    when no usable error information is available. Points with zero/
    unknown error get the same weight as the most precise point, rather
    than zero (dropped) or infinite (dominating) weight.

    Returns an object with .slope, .intercept, .rvalue (non-negative sqrt
    of weighted R^2, used only as a fit-quality score) and .sigma (the
    error-weighted RMS of the residuals, data scatter around the fit,
    not the fit parameters' own uncertainty).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    xerr = np.zeros(n) if xerr is None else np.nan_to_num(np.asarray(xerr, dtype=float), nan=0.0)
    yerr = np.zeros(n) if yerr is None else np.nan_to_num(np.asarray(yerr, dtype=float), nan=0.0)
    variance = xerr**2 + yerr**2

    if n < 2 or not np.any(variance > 0):
        result = linregress(x, y)
        residuals = y - (result.slope * x + result.intercept)
        sigma = float(np.std(residuals)) if n > 2 else 0.0
        return SimpleNamespace(
            slope=result.slope, intercept=result.intercept, rvalue=result.rvalue, sigma=sigma
        )

    variance = np.where(variance > 0, variance, variance[variance > 0].min())
    weights = 1.0 / np.sqrt(variance)

    slope, intercept = np.polyfit(x, y, deg=1, w=weights)
    fit_y = slope * x + intercept
    residual_ss = np.sum((weights * (y - fit_y)) ** 2)
    weighted_mean_y = np.average(y, weights=weights**2)
    total_ss = np.sum((weights * (y - weighted_mean_y)) ** 2)
    r_squared = 1.0 - residual_ss / total_ss if total_ss > 0 else 0.0
    rvalue = np.sqrt(max(r_squared, 0.0))
    # error-weighted RMS of the residuals, the "1 sigma" data-scatter band
    sigma = float(np.sqrt(np.average((y - fit_y) ** 2, weights=weights**2)))

    return SimpleNamespace(
        slope=float(slope), intercept=float(intercept), rvalue=float(rvalue), sigma=sigma
    )


def get_model(catalog, mappings=None):
    """Get model object from file catalog.

    If `mappings` is provided (dict of column mappings), unsupported catalog
    formats will be converted using those mappings and a Tigger SkyModel will
    be saved as <catalog>*.lsm.html. If a phase centre cannot be determined
    it will be left unset and a warning is emitted (plots will skip colorbar).
    """

    def _read_commented_ascii(catalog_file, header_startswith, header_strip_prefix=None):
        header = None
        rows = []
        with open(catalog_file) as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.startswith(header_startswith):
                    header_line = stripped
                    if header_strip_prefix and stripped.startswith(header_strip_prefix):
                        header_line = stripped[len(header_strip_prefix) :].strip()
                    header = header_line.split()
                    continue
                if stripped.startswith("#"):
                    continue
                tokens = stripped.split()
                rows.append(tokens)

        if not header or not rows:
            return None

        parsed_rows = []
        ncols = len(header)
        for tokens in rows:
            if len(tokens) < ncols:
                continue
            if len(tokens) > ncols:
                tokens = tokens[: ncols - 1] + [" ".join(tokens[ncols - 1 :])]
            parsed_rows.append(tokens)

        if not parsed_rows:
            return None
        return Table(rows=parsed_rows, names=header)

    def _src_value(src, keys, default=0.0):
        for key in keys:
            try:
                value = src[key]
                if np.ma.is_masked(value):
                    continue
                number = float(value)
                if not np.isfinite(number):
                    continue
                return number
            except Exception:
                continue
        return default

    def tigger_src_ascii(src, idx):
        """Get ascii catalog source as a tigger source"""

        def _clean_err(value):
            try:
                number = float(value)
            except Exception:
                return 0.0
            if not np.isfinite(number) or number < 0:
                return 0.0
            return number

        name = str(src["name"]) if "name" in src.colnames else f"SRC{idx}"
        i_flux = _src_value(src, ["int_flux", "peak_flux", "i"], 0.0)
        i_flux_err = _clean_err(_src_value(src, ["err_int_flux", "err_peak_flux", "i_err"], 0.0))
        flux = ModelClasses.Polarization(i_flux, 0, 0, 0, I_err=i_flux_err)
        if "ra" not in src.colnames and "lon" in src.colnames:
            # aegean auto-detects Galactic-frame images and renames its
            # ra/dec columns to lon/lat, these are GLON/GLAT in degrees,
            # not equatorial, so they require a frame conversion rather than
            # a plain re-label (same bug class fixed for breizorro/pybdsf).
            lon_deg = _src_value(src, ["lon"], 0.0)
            lat_deg = _src_value(src, ["lat"], 0.0)
            icrs = SkyCoord(l=lon_deg * u.deg, b=lat_deg * u.deg, frame="galactic").icrs
            ra, dec = icrs.ra.rad, icrs.dec.rad
            ra_err = np.deg2rad(_src_value(src, ["err_lon"], 0.0))
            dec_err = np.deg2rad(_src_value(src, ["err_lat"], 0.0))
        else:
            ra, ra_err = map(
                np.deg2rad,
                (
                    _src_value(src, ["ra", "ra_d", "RA"], 0.0),
                    _src_value(src, ["err_ra", "ra_d_err", "E_RA"], 0.0),
                ),
            )
            dec, dec_err = map(
                np.deg2rad,
                (
                    _src_value(src, ["dec", "dec_d", "DEC"], 0.0),
                    _src_value(src, ["err_dec", "dec_d_err", "E_DEC"], 0.0),
                ),
            )
        pos = ModelClasses.Position(ra, dec, ra_err=ra_err, dec_err=dec_err)
        if {"a", "b", "pa"}.issubset(src.colnames):
            ex, ex_err = map(
                np.deg2rad,
                (
                    _src_value(src, ["a"], 0.0) / 3600.0,
                    _clean_err(_src_value(src, ["err_a"], 0.0)) / 3600.0,
                ),
            )
            ey, ey_err = map(
                np.deg2rad,
                (
                    _src_value(src, ["b"], 0.0) / 3600.0,
                    _clean_err(_src_value(src, ["err_b"], 0.0)) / 3600.0,
                ),
            )
            pa, pa_err = map(
                np.deg2rad,
                (
                    _src_value(src, ["pa"], 0.0),
                    _clean_err(_src_value(src, ["err_pa"], 0.0)),
                ),
            )
            shape = (
                ModelClasses.Gaussian(ex, ey, pa, ex_err=ex_err, ey_err=ey_err, pa_err=pa_err)
                if ex and ey
                else None
            )
        else:
            shape = None
        source = SkyModel.Source(name, pos, flux, shape=shape)
        # Adding source peak flux (error) as extra flux attributes for sources,
        # and to avoid null values for point sources I_peak = src["Total_flux"]
        if shape and "peak_flux" in src.colnames:
            source.setAttribute("I_peak", _src_value(src, ["peak_flux"], i_flux))
            source.setAttribute(
                "I_peak_err", _clean_err(_src_value(src, ["err_peak_flux"], i_flux_err))
            )
        else:
            source.setAttribute("I_peak", i_flux)
            source.setAttribute("I_peak_err", i_flux_err)
        return source

    def tigger_src_nvss(src, idx):
        """Get ascii catalog source as a tigger source"""

        name = "SRC%d" % idx
        flux = ModelClasses.Polarization(
            float(src["S1.4"] / 1000.0), 0, 0, 0, I_err=float(src["e_S1.4"] / 1000.0)
        )
        ra, ra_err = map(
            np.deg2rad, (float(ra2deg(src["RAJ2000"])), float(src["e_RAJ2000"] / 3600.0))
        )
        dec, dec_err = map(
            np.deg2rad, (float(dec2deg(src["DEJ2000"])), float(src["e_DEJ2000"] / 3600.0))
        )
        pos = ModelClasses.Position(ra, dec, ra_err=ra_err, dec_err=dec_err)
        ex, ex_err = map(np.deg2rad, (float(src["MajAxis"]), float(0.00)))
        ey, ey_err = map(np.deg2rad, (float(src["MinAxis"]), float(0.00)))
        pa, pa_err = map(np.deg2rad, (float(0.00), float(0.00)))
        if ex and ey:
            shape = ModelClasses.Gaussian(ex, ey, pa, ex_err=ex_err, ey_err=ey_err, pa_err=pa_err)
        else:
            shape = None
        source = SkyModel.Source(name, pos, flux, shape=shape)
        # Adding source peak flux (error) as extra flux attributes for sources,
        # and to avoid null values for point sources I_peak = src["Total_flux"]
        source.setAttribute("I_peak", float(src["S1.4"] / 1000.0))
        source.setAttribute("I_peak_err", float(src["e_S1.4"] / 1000.0))
        return source

    def tigger_src_sumss(src, idx):
        """Get ascii catalog source as a tigger source"""

        name = "SRC%d" % idx
        flux = ModelClasses.Polarization(
            float(src["St"] / 1000.0), 0, 0, 0, I_err=float(src["e_St1.4"] / 1000.0)
        )
        ra, ra_err = map(
            np.deg2rad, (float(ra2deg(src["RAJ2000"])), float(src["e_RAJ2000"] / 3600.0))
        )
        dec, dec_err = map(
            np.deg2rad, (float(dec2deg(src["DEJ2000"])), float(src["e_DEJ2000"] / 3600.0))
        )
        pos = ModelClasses.Position(ra, dec, ra_err=ra_err, dec_err=dec_err)
        ex, ex_err = map(np.deg2rad, (float(src["MajAxis"]), float(0.00)))
        ey, ey_err = map(np.deg2rad, (float(src["MinAxis"]), float(0.00)))
        pa, pa_err = map(np.deg2rad, (float(src["PA"]), float(0.00)))
        if ex and ey:
            shape = ModelClasses.Gaussian(ex, ey, pa, ex_err=ex_err, ey_err=ey_err, pa_err=pa_err)
        else:
            shape = None
        source = SkyModel.Source(name, pos, flux, shape=shape)
        # Adding source peak flux (error) as extra flux attributes for sources,
        # and to avoid null values for point sources I_peak = src["Total_flux"]
        source.setAttribute("I_peak", float(src["Sp"] / 1000.0))
        source.setAttribute("I_peak_err", float(src["e_Sp"] / 1000.0))
        return source

    def tigger_src_racs(src, idx):
        """Get RACS (racs-low, racs-mid, or racs-high) catalog source as
        a tigger source. Column names differ slightly between the Vizier
        tables (racs-low: amaj/bmin/Fpk, plus per-source errors;
        racs-mid/racs-high: Maj/Min/Fpeak, no per-source errors at all)."""

        def _col(names, default=0.0):
            for name in names:
                if name in src.colnames:
                    return float(src[name])
            return default

        name = "SRC%d" % idx
        flux = ModelClasses.Polarization(
            _col(["Ftot"]) / 1000.0, 0, 0, 0, I_err=_col(["e_Ftot"]) / 1000.0
        )
        # RACS RAJ2000/DEJ2000 are already decimal degrees (unlike NVSS/
        # SUMSS's sexagesimal strings)
        ra, ra_err = map(
            np.deg2rad, (_col(["RAJ2000"]), _col(["e_RAJ2000"]) / 3600.0)
        )
        dec, dec_err = map(
            np.deg2rad, (_col(["DEJ2000"]), _col(["e_DEJ2000"]) / 3600.0)
        )
        pos = ModelClasses.Position(ra, dec, ra_err=ra_err, dec_err=dec_err)
        ex, ex_err = map(np.deg2rad, (_col(["amaj", "Maj"]) / 3600.0, _col(["e_amaj"]) / 3600.0))
        ey, ey_err = map(np.deg2rad, (_col(["bmin", "Min"]) / 3600.0, _col(["e_bmin"]) / 3600.0))
        pa, pa_err = map(np.deg2rad, (_col(["PA"]), _col(["e_PA"])))
        if ex and ey:
            shape = ModelClasses.Gaussian(ex, ey, pa, ex_err=ex_err, ey_err=ey_err, pa_err=pa_err)
        else:
            shape = None
        source = SkyModel.Source(name, pos, flux, shape=shape)
        source.setAttribute("I_peak", _col(["Fpk", "Fpeak"]) / 1000.0)
        source.setAttribute("I_peak_err", _col(["e_Fpk", "e_Fpeak"]) / 1000.0)
        return source

    def tigger_src_vlass(src, idx):
        """Get VLASS (CIRADA component catalogue) source as a tigger
        source. RAJ2000/DEJ2000 already decimal degrees; deconvolved
        shape (DCMaj/DCMin/DCPA) has no per-source shape errors."""

        name = "SRC%d" % idx
        flux = ModelClasses.Polarization(
            float(src["Ftot"]) / 1000.0, 0, 0, 0, I_err=float(src["e_Ftot"]) / 1000.0
        )
        ra = np.deg2rad(float(src["RAJ2000"]))
        dec = np.deg2rad(float(src["DEJ2000"]))
        pos = ModelClasses.Position(ra, dec, ra_err=0.0, dec_err=0.0)
        ex = np.deg2rad(float(src["DCMaj"]) / 3600.0)
        ey = np.deg2rad(float(src["DCMin"]) / 3600.0)
        pa = np.deg2rad(float(src["DCPA"]))
        if ex and ey:
            shape = ModelClasses.Gaussian(ex, ey, pa, ex_err=0.0, ey_err=0.0, pa_err=0.0)
        else:
            shape = None
        source = SkyModel.Source(name, pos, flux, shape=shape)
        source.setAttribute("I_peak", float(src["Fpeak"]) / 1000.0)
        source.setAttribute("I_peak_err", float(src["e_Fpeak"]) / 1000.0)
        return source

    def tigger_src_fits(src, idx, freq0=None):
        """Get fits catalog source as a tigger source"""

        name = "SRC%d" % idx
        flux = ModelClasses.Polarization(
            float(src["Total_flux"]), 0, 0, 0, I_err=float(src["E_Total_flux"])
        )
        ra, ra_err = map(np.deg2rad, (float(src["RA"]), float(src["E_RA"])))
        dec, dec_err = map(np.deg2rad, (float(src["DEC"]), float(src["E_DEC"])))
        pos = ModelClasses.Position(ra, dec, ra_err=ra_err, dec_err=dec_err)
        ex, ex_err = map(np.deg2rad, (float(src["DC_Maj"]), float(src["E_DC_Maj"])))
        ey, ey_err = map(np.deg2rad, (float(src["DC_Min"]), float(src["E_DC_Min"])))
        pa, pa_err = map(np.deg2rad, (float(src["PA"]), float(src["E_PA"])))
        # Try to get spectral index

        if ex and ey:
            shape = ModelClasses.Gaussian(ex, ey, pa, ex_err=ex_err, ey_err=ey_err, pa_err=pa_err)
        else:
            shape = None
        source = SkyModel.Source(name, pos, flux, shape=shape)
        # Adding source peak flux (error) as extra flux attributes for sources,
        # and to avoid null values for point sources I_peak = src["Total_flux"]
        if shape:
            pass  # TODO: Check for other models what peak is
            # source.setAttribute("I_peak", src["Peak_flux"])
            # source.setAttribute("I_peak_err", src["E_peak_flux"])
        else:
            source.setAttribute("I_peak", src["Total_flux"])
            source.setAttribute("I_peak_err", src["E_Total_flux"])
        if freq0:
            try:
                spi, spi_err = (src["Spec_Indx"], src["E_Spec_Indx"])
                source.spectrum = ModelClasses.SpectralIndex(spi, freq0)
                source.setAttribute("spi_error", spi_err)
            except (KeyError, ValueError):
                pass
        return source

    def tigger_src_wsclean(src, idx):
        """Get ascii catalog source as a tigger source"""

        name = src["col1"]
        flux = ModelClasses.Polarization(float(src["col5"]), 0, 0, 0, I_err=float(0.00))
        ra, ra_err = map(np.deg2rad, (float(ra2deg(src["col3"])), float(0.00)))
        dec, dec_err = map(np.deg2rad, (float(dec2deg(src["col4"])), float(0.00)))
        pos = ModelClasses.Position(ra, dec, ra_err=ra_err, dec_err=dec_err)
        ex, ex_err = map(
            np.deg2rad,
            (
                float(src["col9"]) if type(src["col9"]) is not np.ma.core.MaskedConstant else 0.00,
                float(0.00),
            ),
        )
        ey, ey_err = map(
            np.deg2rad,
            (
                float(src["col10"])
                if type(src["col10"]) is not np.ma.core.MaskedConstant
                else 0.00,
                float(0.00),
            ),
        )
        pa, pa_err = map(np.deg2rad, (float(0.00), float(0.00)))
        if ex and ey:
            shape = ModelClasses.Gaussian(ex, ey, pa, ex_err=ex_err, ey_err=ey_err, pa_err=pa_err)
        else:
            shape = None
        source = SkyModel.Source(name, pos, flux, shape=shape)
        # Adding source peak flux (error) as extra flux attributes for sources,
        # and to avoid null values for point sources I_peak = src["Total_flux"]
        source.setAttribute("I_peak", float(src["col5"]))
        source.setAttribute("I_peak_err", float(0.00))
        return source

    def tigger_src_pybdsf_txt(src, idx):
        """Get pybdsf txt catalog source as a tigger source"""

        name = "SRC%d" % idx
        i_flux = _src_value(src, ["Total_flux", "Peak_flux"], 0.0)
        i_flux_err = _src_value(src, ["E_Total_flux", "E_Peak_flux"], 0.0)
        flux = ModelClasses.Polarization(i_flux, 0, 0, 0, I_err=i_flux_err)
        ra, ra_err = map(np.deg2rad, (_src_value(src, ["RA"]), _src_value(src, ["E_RA"])))
        dec, dec_err = map(np.deg2rad, (_src_value(src, ["DEC"]), _src_value(src, ["E_DEC"])))
        pos = ModelClasses.Position(ra, dec, ra_err=ra_err, dec_err=dec_err)

        ex, ex_err = map(
            np.deg2rad,
            (_src_value(src, ["DC_Maj", "Maj"]), _src_value(src, ["E_DC_Maj", "E_Maj"])),
        )
        ey, ey_err = map(
            np.deg2rad,
            (_src_value(src, ["DC_Min", "Min"]), _src_value(src, ["E_DC_Min", "E_Min"])),
        )
        pa, pa_err = map(np.deg2rad, (_src_value(src, ["PA"]), _src_value(src, ["E_PA"])))
        shape = (
            ModelClasses.Gaussian(ex, ey, pa, ex_err=ex_err, ey_err=ey_err, pa_err=pa_err)
            if ex and ey
            else None
        )
        source = SkyModel.Source(name, pos, flux, shape=shape)
        source.setAttribute("I_peak", _src_value(src, ["Peak_flux", "Total_flux"], 0.0))
        source.setAttribute("I_peak_err", _src_value(src, ["E_Peak_flux", "E_Total_flux"], 0.0))
        return source

    def tigger_src_breizorro_txt(src, idx):
        """Get breizorro txt catalog source as a tigger source"""

        name = str(src["name"]) if "name" in src.colnames else "SRC%d" % idx
        i_flux = _src_value(src, ["i"], 0.0)
        i_flux_err = _src_value(src, ["i_err"], 0.0)
        flux = ModelClasses.Polarization(i_flux, 0, 0, 0, I_err=i_flux_err)
        # RA and Ra_err as ra_d and ra_d_err in degrees, and dec and dec_err as dec_d and dec_d_err in degrees
        ra, ra_err = map(np.deg2rad, (_src_value(src, ["ra_d"]), _src_value(src, ["ra_d_err"])))
        dec, dec_err = map(np.deg2rad, (_src_value(src, ["dec_d"]), _src_value(src, ["dec_d_err"])))
        pos = ModelClasses.Position(ra, dec, ra_err=ra_err, dec_err=dec_err)

        ex = np.deg2rad(_src_value(src, ["emaj_s"], 0.0) / 3600.0)
        ey = np.deg2rad(_src_value(src, ["emin_s"], 0.0) / 3600.0)
        pa = np.deg2rad(_src_value(src, ["pa_d"], 0.0))
        shape = (
            ModelClasses.Gaussian(ex, ey, pa, ex_err=0.0, ey_err=0.0, pa_err=0.0)
            if ex and ey
            else None
        )

        source = SkyModel.Source(name, pos, flux, shape=shape)
        source.setAttribute("I_peak", i_flux)
        source.setAttribute("I_peak_err", i_flux_err)
        return source

    tfile = tempfile.NamedTemporaryFile(suffix=".txt")
    tfile.flush()
    with open(tfile.name, "w") as stdw:
        stdw.write("#format:name ra_d dec_d i emaj_s emin_s pa_d\n")
    model = Tigger.load(tfile.name)
    tfile.close()
    ext = os.path.splitext(catalog)[-1]
    if ext in [".html", ".txt"]:
        if "catalog_table" in catalog and not catalog.endswith(".html"):
            data = Table.read(catalog, format="ascii")
            for i, src in enumerate(data):
                # Check which online catalog the source belongs to
                # Prefix is in the name by default when created
                if "nvss" in catalog and not catalog.endswith(".html"):
                    model.sources.append(tigger_src_nvss(src, i))
                if "sumss" in catalog and not catalog.endswith(".html"):
                    model.sources.append(tigger_src_sumss(src, i))
                if "racs" in catalog and not catalog.endswith(".html"):
                    model.sources.append(tigger_src_racs(src, i))
                if "vlass" in catalog and not catalog.endswith(".html"):
                    model.sources.append(tigger_src_vlass(src, i))
            centre = _get_phase_centre(model)
            model.ra0, model.dec0 = map(np.deg2rad, centre)
            model.save(catalog[:-4] + ".lsm.html")
        elif "sources.txt" in catalog:
            data = Table.read(catalog, format="ascii")
            for i, src in enumerate(data):
                if i:
                    model.sources.append(tigger_src_wsclean(src, i))
            centre = _get_phase_centre(model)
            model.ra0, model.dec0 = map(np.deg2rad, centre)
            model.save(catalog[:-4] + ".lsm.html")
        elif (
            ext == ".txt"
            and _read_commented_ascii(catalog, "#format:", header_strip_prefix="#format:")
            is not None
        ):
            data = _read_commented_ascii(catalog, "#format:", header_strip_prefix="#format:")
            if data is None:
                model = Tigger.load(catalog)
            else:
                cols = set(data.colnames)
                breizorro_required = {"name", "ra_d", "dec_d", "i", "emaj_s", "emin_s", "pa_d"}
                breizorro_excluded = {"spi", "freq0"}
                is_breizorro_txt = breizorro_required.issubset(cols) and not cols.intersection(
                    breizorro_excluded
                )

                if is_breizorro_txt:
                    for i, src in enumerate(data):
                        model.sources.append(tigger_src_breizorro_txt(src, i))
                    fits_file = None
                    for marker in ("-breizorro_catalog", "-breizorro"):
                        if marker in catalog:
                            fits_file = catalog.split(marker)[0] + ".fits"
                            break
                    centre = _resolve_phase_centre(fits_file, model)
                    model.ra0, model.dec0 = map(np.deg2rad, centre)
                    model.save(catalog[:-4] + ".lsm.html")
                else:
                    model = Tigger.load(catalog)
        elif (
            ext == ".txt"
            and _read_commented_ascii(catalog, "# Source_id", header_strip_prefix="# ") is not None
        ):
            data = _read_commented_ascii(catalog, "# Source_id", header_strip_prefix="# ")
            if data is None:
                model = Tigger.load(catalog)
            else:
                for i, src in enumerate(data):
                    model.sources.append(tigger_src_pybdsf_txt(src, i))
                fits_file = catalog.replace("-pybdsf.txt", ".fits")
                centre = _resolve_phase_centre(fits_file, model)
                model.ra0, model.dec0 = map(np.deg2rad, centre)
                model.save(catalog[:-4] + ".lsm.html")
        elif ext == ".txt":
            try:
                data = Table.read(catalog, format="ascii")
            except Exception:
                model = Tigger.load(catalog)
            else:
                # Only the flux + position columns are required to recognise an
                # Aegean-style catalogue, shape/error columns (a, err_a, b,
                # err_b, pa, err_pa, err_peak_flux) vary between Aegean's
                # "component" and "island" table variants and are already
                # handled as optional by tigger_src_ascii itself (shape is
                # built only `if {"a","b","pa"}.issubset(src.colnames)`,
                # everything else falls back to sane defaults via
                # _src_value/_clean_err). Requiring the full set here rejected
                # genuine Aegean island-table catalogues outright.
                aegean_columns = {"int_flux", "peak_flux"}
                has_position_cols = {"ra", "dec"}.issubset(data.colnames) or {
                    "lon", "lat",
                }.issubset(data.colnames)
                if aegean_columns.issubset(set(data.colnames)) and has_position_cols:
                    for i, src in enumerate(data):
                        model.sources.append(tigger_src_ascii(src, i))
                    fits_file = None
                    for suffix in ("_aegean_isl.txt", "_aegean_comp.txt"):
                        if suffix in catalog:
                            fits_file = catalog.replace(suffix, ".fits")
                            break
                    if fits_file is None:
                        fits_file = os.path.splitext(catalog)[0] + ".fits"
                    centre = _resolve_phase_centre(fits_file, model)
                    model.ra0, model.dec0 = map(np.deg2rad, centre)
                    model.save(catalog[:-4] + ".lsm.html")
                else:
                    model = Tigger.load(catalog)
        else:
            model = Tigger.load(catalog)
    if ext in [".tab", ".csv"]:
        data = Table.read(catalog, format="ascii")
        fits_file = None
        if ext == ".tab":
            if "_aegean_comp.tab" in catalog:
                fits_file = catalog.split("_aegean_comp.tab")[0] + ".fits"
            elif "_aegean_isle.tab" in catalog:
                fits_file = catalog.split("_aegean_isle.tab")[0] + ".fits"
        elif "_aegean_comp.csv" in catalog:
            fits_file = catalog.split("_aegean_comp.csv")[0] + ".fits"

        # Only the flux + position columns are required to recognise an Aegean-
        # style catalogue, see the matching .txt branch above for why the
        # full shape/error column set (a, err_a, b, err_b, pa, err_pa,
        # err_peak_flux) must not be required here: it varies between
        # Aegean's "component" and "island" table variants, and
        # tigger_src_ascii already treats all of it as optional.
        aegean_columns = {"int_flux", "peak_flux"}
        has_position_cols = {"ra", "dec"}.issubset(data.colnames) or {
            "lon", "lat",
        }.issubset(data.colnames)
        if aegean_columns.issubset(set(data.colnames)) and has_position_cols:
            # Build sources regardless of whether fits_file resolved to an
            # existing path, a missing reference image (e.g. because the
            # catalog was written under a custom --table name that doesn't
            # match the input image's path/basename) should only cost us the
            # phase-centre metadata, not silently drop every source.
            for i, src in enumerate(data):
                model.sources.append(tigger_src_ascii(src, i))
            centre = _resolve_phase_centre(fits_file, model)
            model.ra0, model.dec0 = map(np.deg2rad, centre)
            model.save(catalog[:-4] + ".lsm.html")
        elif mappings:
            model = convert_catalog_with_mapping(catalog, mappings)
            lsm_path = os.path.splitext(catalog)[0] + ".lsm.html"
            if not os.path.exists(lsm_path):
                model.save(lsm_path)
    if ext in [".fits"]:
        data = Table.read(catalog, format="fits")
        fits_file = catalog.split("-pybdsf")[0] + ".fits" if "-pybdsf" in catalog else None
        try:
            fitsinfo = fitsInfo(fits_file) if fits_file else None
        except Exception:
            fitsinfo = None
        freq0 = fitsinfo["freq0"] if fitsinfo else None
        for i, src in enumerate(data):
            model.sources.append(tigger_src_fits(src, i, freq0))
        centre = (fitsinfo["centre"] if fitsinfo else None) or _get_phase_centre(model)
        model.ra0, model.dec0 = map(np.deg2rad, centre)
        model.save(catalog[:-5] + ".lsm.html")
    # If an unsupported format was provided but mappings supplied, try conversion
    if model is None and mappings:
        try:
            model = convert_catalog_with_mapping(catalog, mappings)
            lsm_path = os.path.splitext(catalog)[0] + ".lsm.html"
            if not os.path.exists(lsm_path):
                model.save(lsm_path)
        except Exception:
            LOGGER.warning("Could not convert %s using provided mappings", catalog)

    # Ensure phase centre information exists; warn if not
    try:
        ra0 = getattr(model, "ra0", None)
        dec0 = getattr(model, "dec0", None)
        if ra0 is None or dec0 is None:
            LOGGER.warning(
                "Phase centre unspecified for %s; plots will omit colorbar unless a phase centre is provided.",
                catalog,
            )
            model.ra0 = None
            model.dec0 = None
    except Exception:
        # Be conservative: if model isn't set or doesn't support attributes, just warn
        LOGGER.warning(
            "Phase centre unspecified for %s; plots will omit colorbar unless a phase centre is provided.",
            catalog,
        )

    return model


def convert_catalog_with_mapping(catalog, mappings):
    """Convert a generic table/catalog to a Tigger SkyModel using user-provided mappings.

    Mappings can use column names or column indices (as strings containing digits).
    Supported mapping keys: 'position_xaxis','position_yaxis','position_err_xaxis',
    'position_err_yaxis','flux_xaxis','flux_yaxis','flux_err_xaxis','flux_err_yaxis','name'

    RA/DEC values may be in degrees or in HH:MM:SS / DD:MM:SS string formats.
    """
    from astropy.table import Table

    data = None
    ext = os.path.splitext(catalog)[-1].lower()
    if ext in [".fits"]:
        data = Table.read(catalog, format="fits")
    else:
        data = Table.read(catalog, format="ascii")

    colnames = list(data.colnames)

    def _resolve_value(row, key):
        if key is None:
            return None
        # If key is a digit string, interpret as column index
        if str(key).isdigit():
            idx = int(key)
            if idx < 0 or idx >= len(colnames):
                raise IndexError(f"Column index {idx} out of range")
            col = colnames[idx]
        else:
            col = key
            if col not in colnames:
                raise KeyError(f"Column {col} not found in {catalog}")
        return row[col]

    def _parse_angle(val, kind="ra"):
        # handle masked or missing values
        try:
            sval = str(val).strip()
        except Exception:
            return None
        if sval == "" or sval == "--":
            return None
        # If contains ':' assume sexagesimal
        if ":" in sval:
            try:
                ang = Angle(sval)
                return np.deg2rad(ang.degree) if kind == "ra" else np.deg2rad(ang.degree)
            except Exception:
                # fallback to ra2deg/dec2deg if available
                if kind == "ra":
                    return np.deg2rad(ra2deg(sval))
                else:
                    return np.deg2rad(dec2deg(sval))
        else:
            # numeric assumed degrees
            try:
                deg = float(sval)
                return np.deg2rad(deg)
            except Exception:
                return None

    def _parse_error(val):
        try:
            sval = str(val).strip()
        except Exception:
            return 0.0
        if sval == "" or sval == "--":
            return 0.0
        try:
            return float(sval)
        except Exception:
            return 0.0

    # Create an empty Tigger SkyModel via Tigger.load on a small ASCII template
    tfile = tempfile.NamedTemporaryFile(suffix=".txt", delete=False)
    try:
        with open(tfile.name, "w") as stdw:
            stdw.write("#format:name ra_d dec_d i emaj_s emin_s pa_d\n")
        model = Tigger.load(tfile.name)
    finally:
        try:
            tfile.close()
        except Exception:
            pass
    for i, row in enumerate(data):
        name = None
        if mappings and mappings.get("name"):
            try:
                name = _resolve_value(row, mappings.get("name"))
            except Exception:
                name = f"SRC{i}"
        if name is None:
            name = f"SRC{i}"

        ra_val = _resolve_value(row, mappings.get("position_xaxis")) if mappings else None
        dec_val = _resolve_value(row, mappings.get("position_yaxis")) if mappings else None
        ra = _parse_angle(ra_val, kind="ra")
        dec = _parse_angle(dec_val, kind="dec")

        ra_err_val = None
        dec_err_val = None
        if mappings and mappings.get("position_err_xaxis"):
            ra_err_val = _resolve_value(row, mappings.get("position_err_xaxis"))
        if mappings and mappings.get("position_err_yaxis"):
            dec_err_val = _resolve_value(row, mappings.get("position_err_yaxis"))
        ra_err = np.deg2rad(_parse_error(ra_err_val)) if ra_err_val is not None else 0.0
        dec_err = np.deg2rad(_parse_error(dec_err_val)) if dec_err_val is not None else 0.0

        flux_val = None
        if mappings and mappings.get("flux_xaxis"):
            flux_val = _resolve_value(row, mappings.get("flux_xaxis"))
        try:
            flux_f = float(flux_val) if flux_val is not None else 0.0
        except Exception:
            flux_f = 0.0

        flux_err_val = None
        if mappings and mappings.get("flux_err_xaxis"):
            flux_err_val = _resolve_value(row, mappings.get("flux_err_xaxis"))
        elif mappings and mappings.get("flux_err_yaxis"):
            flux_err_val = _resolve_value(row, mappings.get("flux_err_yaxis"))
        flux_err_f = _parse_error(flux_err_val)

        # Use the user-specified position uncertainties when available.
        pos = ModelClasses.Position(ra or 0.0, dec or 0.0, ra_err=ra_err, dec_err=dec_err)
        flux = ModelClasses.Polarization(flux_f, 0, 0, 0, I_err=flux_err_f)
        source = SkyModel.Source(str(name), pos, flux)
        # set I_peak as integrated flux fallback
        source.setAttribute("I_peak", flux_f)
        source.setAttribute("I_peak_err", flux_err_f)
        if ra_err:
            source.setAttribute("ra_err", ra_err)
        if dec_err:
            source.setAttribute("dec_err", dec_err)
        source.setAttribute("flux_err", flux_err_f)
        model.sources.append(source)

    return model


def get_detected_sources_properties(
    model_1,
    model_2,
    tolerance=1.0,
    shape_limit=16.0,
    all_sources=False,
    off_axis=None,
    flux_units="milli",
    model_1_mappings=None,
    model_2_mappings=None,
    phase_centre=None,
):
    """Extracts the output simulation sources properties.

    Parameters
    ----------
    models_1 : file
        Tigger formatted or txt model 1 file
    models_2 : file
        Compare all sources in the catalog (else only sources with maj<shape_limit)
    tolerance : float
        Tolerace to cross-match sources
    shape_limit: float
        Cross match only sources with maj-axis less than this value
    off_axis: float
        Cross-match only sources within this distance from the centre

    Returns
    -------
    (targets_flux, targets_scale, targets_position) : tuple
        Tuple of target flux, morphology and astrometry information

    """

    def _source_flux_for_matching(source):
        int_flux = source.flux.I if source.flux.I else 0.0
        int_flux_err = source.flux.I_err if source.flux.I_err else 0.0

        if source.shape:
            return int_flux, int_flux_err

        try:
            peak_flux = source.getTag("I_peak")
        except Exception:
            peak_flux = None
        try:
            peak_flux_err = source.getTag("I_peak_err")
        except Exception:
            peak_flux_err = None

        if peak_flux is not None:
            try:
                peak_flux = float(peak_flux)
            except Exception:
                peak_flux = None
        if peak_flux_err is not None:
            try:
                peak_flux_err = float(peak_flux_err)
            except Exception:
                peak_flux_err = None

        if peak_flux is not None and np.isfinite(peak_flux) and peak_flux > 0:
            if peak_flux_err is None or not np.isfinite(peak_flux_err) or peak_flux_err < 0:
                peak_flux_err = int_flux_err
            return peak_flux, peak_flux_err

        return int_flux, int_flux_err

    model_lsm1 = get_model(model_1, mappings=model_1_mappings)
    model_lsm2 = get_model(model_2, mappings=model_2_mappings)
    # Sources from the input model
    model1_sources = model_lsm1.sources
    # {"source_name": [I_out, I_out_err, I_in, source_name]}
    targets_flux = dict()  # recovered sources flux
    # {"source_name": [delta_pos_angle_arc_sec, ra_offset, dec_offset,
    #                  delta_phase_centre_arc_sec, I_in, source_name]
    targets_position = dict()  # recovered sources position
    # {"source_name: [shape_out=(maj, min, angle), shape_out_err=, shape_in=,
    #                 scale_out, scale_out_err, I_in, source_name]
    targets_scale = dict()  # recovered sources scale
    deci = DECIMALS  # round off to this decimal places
    tolerance_arcsec = tolerance  # keep the original for the low-match-count hint below
    tolerance *= np.pi / (3600.0 * 180)  # Convert to radians
    names = dict()
    # Always take only the closest source as the match. This is deliberate and not
    # configurable: admitting several nearby sources as one match merges them, which
    # distorts both the flux and the position residuals and has repeatedly produced
    # misleading comparison statistics. A -closest/--closest CLI flag used to advertise
    # this as configurable while being overwritten here, so it was removed rather than
    # made to work.
    closest_only = True
    n_sources1 = len(model1_sources)
    match_start_time = time.time()
    last_progress_log = match_start_time
    for i, model1_source in enumerate(model1_sources):
        # Cross-matching large catalogues can take
        # several minutes, therefore log periodically so a
        # slow-but-working run isn't indistinguishable from a hang.
        now = time.time()
        if now - last_progress_log > 30:
            LOGGER.info(
                "Cross-matching: %d/%d sources checked (%.0fs elapsed)",
                i,
                n_sources1,
                now - match_start_time,
            )
            last_progress_log = now
        I_out = 0.0
        I_out_err = 0.0
        source1_name = model1_source.name
        ra1 = model1_source.pos.ra
        dec1 = model1_source.pos.dec
        ra_err1 = model1_source.pos.ra_err
        dec_err1 = model1_source.pos.dec_err
        I_in, I_in_err = _source_flux_for_matching(model1_source)
        model2_sources = model_lsm2.getSourcesNear(ra1, dec1, tolerance)
        if not model2_sources:
            continue
        # More than one source detected, thus we sum up all the detected sources with
        # a radius equal to the beam size in radians around the true target coordinate
        # Or use the closest source only
        if closest_only:
            if len(model2_sources) > 1:
                rdist = np.array(
                    [
                        _source_angular_dist_pos_angle(model1_source, model2_source)[0]
                        for model2_source in model2_sources
                    ]
                )
                model2_sources = [model2_sources[np.argmin(rdist)]]

        I_out_err_list = []
        I_out_list = []
        for target in model2_sources:
            target_flux, target_flux_err = _source_flux_for_matching(target)
            I_out_list.append(target_flux)
            I_out_err_list.append(target_flux_err * target_flux_err)

        if I_out_list[0] > 0.0:
            model2_source = model2_sources[0]
            if model1_source.shape:
                shape_in = tuple(map(rad2arcsec, model1_source.shape.getShape()))
                shape_in_err_raw = model1_source.shape.getShapeErr()
                shape_in_err = (
                    tuple(map(rad2arcsec, shape_in_err_raw))
                    if shape_in_err_raw is not None
                    else (0, 0, 0)
                )
            else:
                shape_in = (0, 0, 0)
                shape_in_err = (0, 0, 0)
            if model2_source.shape:
                shape_out = tuple(map(rad2arcsec, model2_source.shape.getShape()))
                shape_out_err_raw = model2_source.shape.getShapeErr()
                shape_out_err = (
                    tuple(map(rad2arcsec, shape_out_err_raw))
                    if shape_out_err_raw is not None
                    else (0, 0, 0)
                )
            else:
                shape_out = (0, 0, 0)
                shape_out_err = (0, 0, 0)
            if not all_sources:
                if shape_out[0] > shape_limit:
                    continue

            if closest_only:
                I_out, I_out_err = _source_flux_for_matching(model2_source)
                ra2 = model2_source.pos.ra
                dec2 = model2_source.pos.dec
                ra_err2 = model2_source.pos.ra_err
                dec_err2 = model2_source.pos.dec_err
            else:
                # weighting with the flux error appears to be dangerous thing as
                # these values are very small taking their reciprocal
                # leads to very high weights
                # Also if the model has no errors this will raise
                # a div by zero exception (ZeroDivisionError)
                try:
                    I_out = sum([val / err for val, err in zip(I_out_list, I_out_err_list)])
                    I_out_err = sum([1.0 / I_out_error for I_out_error in I_out_err_list])
                    I_out_var_err = np.sqrt(1.0 / I_out_err)
                    I_out /= I_out_err
                    I_out_err = I_out_var_err
                    ra2 = np.sum([src.pos.ra * src.flux.I for src in model2_sources]) / np.sum(
                        [src.flux.I for src in model2_sources]
                    )
                    dec2 = np.sum([src.pos.dec * src.flux.I for src in model2_sources]) / np.sum(
                        [src.flux.I for src in model2_sources]
                    )
                    # Get position weighted error
                    # _err_a = np.sqrt(np.sum([np.sqrt((src.flux.I_err/src.flux.I)**2 +
                    #                          (src.pos.ra_err/src.pos.ra)**2)*np.abs(src.flux.I*src.pos.ra)
                    #                  for src in model2_sources]))
                    # _a = np.sum([src.flux.I*src.pos.ra for src in model2_sources])
                    # _err_b = np.sqrt(np.sum([src.flux.I_err**2 for src in model2_sources]))
                    # _b = np.sum([src.flux.I for src in model2_sources])
                    # ra_err = np.abs(ra) * (np.sqrt((_err_a / _a)**2 + (_err_b / _b)**2))
                    # _err_a = np.sqrt(np.sum([np.sqrt((src.flux.I_err/src.flux.I)**2 +
                    #                          (src.pos.ra_err/src.pos.dec)**2)*abs(src.flux.I*src.pos.dec)
                    #                  for src in model2_sources]))
                    # _a = np.sum([src.flux.I*src.pos.dec for src in model2_sources])
                    # _err_b = np.sqrt(np.sum([src.flux.I_err**2 for src in model2_sources]))
                    # _b = np.sum([src.flux.I for src in model2_sources])
                    # dec_err = np.abs(dec) * (np.sqrt((_err_a / _a)**2 + (_err_b / _b)**2))
                    ra_err2 = sorted(model2_sources, key=lambda x: x.flux.I, reverse=True)[
                        0
                    ].pos.ra_err
                    dec_err2 = sorted(model2_sources, key=lambda x: x.flux.I, reverse=True)[
                        0
                    ].pos.dec_err
                except ZeroDivisionError:
                    if len(model2_sources) > 1:
                        LOGGER.warning(
                            "Position ({}, {}): Since more than one source is detected"
                            " at the matched position,"
                            "only the closest to the matched position will be considered."
                            "NB: This is because model2 does not have photometric errors."
                            "otherwise a weighted average source would be returned".format(
                                rad2deg(ra1), rad2deg(dec1)
                            )
                        )
                        rdist = np.array(
                            [
                                _source_angular_dist_pos_angle(model2_source, model1_source)[0]
                                for model2_source in model2_sources
                            ]
                        )
                        model2_sources = [model2_sources[np.argmin(rdist)]]
                    model2_source = model2_sources[0]
                    I_out, I_out_err = _source_flux_for_matching(model2_source)
                    ra2 = model2_source.pos.ra
                    dec2 = model2_source.pos.dec
                    ra_err2 = model2_source.pos.ra_err
                    dec_err2 = model2_source.pos.dec_err

            RA0, DEC0 = model_lsm1.ra0, model_lsm1.dec0
            if (RA0 is None or DEC0 is None) and phase_centre:
                RA0, DEC0 = map(np.deg2rad, phase_centre)
            source2_name = model2_source.name

            if ra2 > np.pi:
                ra2 -= 2.0 * np.pi
            if ra1 > np.pi:
                ra1 -= 2.0 * np.pi
            # angular_dist_pos_angle expects/returns radians, convert the
            # output to arcsec, not the inputs.
            delta_pos_angle_arc_sec = angular_dist_pos_angle(ra1, dec1, ra2, dec2)[0]
            delta_pos_angle_arc_sec = rad2arcsec(delta_pos_angle_arc_sec)
            delta_pos_angle_arc_sec = float("{0:.7f}".format(delta_pos_angle_arc_sec))
            if RA0 is not None and DEC0 is not None:
                delta_phase_centre = angular_dist_pos_angle(RA0, DEC0, ra2, dec2)
                delta_phase_centre_arc_sec = rad2arcsec(delta_phase_centre[0])
            else:
                delta_phase_centre_arc_sec = None

            src_scale = get_src_scale(model2_source.shape)

            if not off_axis:
                off_axis = 360.0
            if delta_phase_centre_arc_sec is None or delta_phase_centre_arc_sec <= deg2arcsec(
                off_axis
            ):
                targets_flux[source2_name] = [
                    I_out,
                    I_out_err,
                    I_in,
                    I_in_err,
                    (source1_name, source2_name),
                ]

                targets_position[source1_name] = [
                    delta_pos_angle_arc_sec,
                    # RA offset scaled by cos(dec): a fixed RA difference
                    # subtends a smaller true angle away from the equator.
                    rad2arcsec((ra2 - ra1) * np.cos(dec1)),
                    rad2arcsec(dec2 - dec1),
                    delta_phase_centre_arc_sec,
                    I_in,
                    rad2arcsec(ra_err2) if ra_err2 is not None else 0.0,
                    rad2arcsec(dec_err2) if dec_err2 is not None else 0.0,
                    (round(rad2deg(ra1), deci), round(rad2deg(dec1), deci)),
                    (source1_name, source2_name),
                ]
                targets_scale[source1_name] = [
                    shape_out,
                    shape_out_err,
                    shape_in,
                    src_scale[0],
                    src_scale[1],
                    I_in,
                    source2_name,
                ]
                names[source1_name] = source2_name
            else:
                LOGGER.info(
                    f"Source {source1_name} will be unmatched "
                    "due to greater distance from phase centre"
                )

    sources1 = model_lsm1.sources
    sources2 = model_lsm2.sources
    targets_not_matching_a, targets_not_matching_b = targets_not_matching(
        sources1, sources2, names, flux_units=flux_units
    )
    sources_overlay = get_source_overlay(sources1, sources2)
    num_of_sources = len(targets_flux)
    LOGGER.info(f"Number of sources matched: {num_of_sources}")
    smaller_catalog = min(len(sources1), len(sources2))
    if smaller_catalog > 0 and num_of_sources / smaller_catalog < 0.05:
        LOGGER.warning(
            f"Only {num_of_sources} source(s) matched out of {smaller_catalog} in the "
            "smaller catalogue. If this is unexpected, try increasing "
            f"-tol/--tolerance (currently {tolerance_arcsec}\") and/or "
            f"-sl/--shape-limit (currently {shape_limit}\"), a too-tight shape_limit "
            "is a common silent cause of few or no matches."
        )
    return (
        targets_flux,
        targets_scale,
        targets_position,
        targets_not_matching_a,
        targets_not_matching_b,
        sources_overlay,
    )


def compare_models(
    models,
    tolerance=1.0,
    plot=True,
    all_sources=False,
    shape_limit=16.0,
    off_axis=None,
    prefix=None,
    flux_plot="log",
    flux_sigma_shade=False,
    fxlabels=None,
    fylabels=None,
    ftitles=None,
    svg=False,
    title_size="16pt",
    x_label_size="12pt",
    y_label_size="12pt",
    legend_size="10pt",
    xmajor_size="8pt",
    ymajor_size="8pt",
    bar_size="12pt",
    bar_major_size="8pt",
    units="milli",
    restored_image=None,
    model_mappings=None,
    phase_centre=None,
    combined_report=False,
    hide_large_flux_errors=False,
):
    """Plot model1 source properties against that of model2

    Parameters
    ----------
    models : dict
        Tigger formatted model files e.g {model1: model2}.
    tolerance : float
        Tolerace in detecting source from model 2 (in arcsec).
    plot : bool
        Output html plot from which a png can be obtained.
    all_source: bool
        Compare all sources in the catalog (else only point-like source)
    shape_limit: float
        Cross match only sources with maj-axis less than this value
    flux_plot: str
        The type of output flux comparison plot (options:log,snr,inout)
    prefix : str
        Prefix for output htmls
    fxlabels : str[]
        X-axis labels for the flux comparison plots
    fylabels : str[]
        Y-axis labels for the flux comparison plots
    fylabels : str[]
        Title labels for the flux comparison plots
    restored_image : str
        Path to restored FITS image to overlay as background in catalog overlay plot

    Returns
    -------
    results : dict
        Dictionary of source properties from each model.

    """
    results = dict()
    if phase_centre is None and restored_image:
        phase_centre = _image_phase_centre(restored_image)
    for _models in models:
        input_model = _models[0]
        output_model = _models[1]
        heading = input_model["label"]
        results[heading] = {"models": [input_model["path"], output_model["path"]]}
        results[heading]["flux"] = []
        results[heading]["shape"] = []
        results[heading]["position"] = []
        # No matching source
        results[heading]["no_match1"] = []
        results[heading]["no_match2"] = []
        results[heading]["overlay"] = []
        props = get_detected_sources_properties(
            "{}".format(input_model["path"]),
            "{}".format(output_model["path"]),
            all_sources=all_sources,
            shape_limit=shape_limit,
            tolerance=tolerance,
            flux_units=units,
            off_axis=off_axis,
            model_1_mappings=(model_mappings[0] if model_mappings else None),
            model_2_mappings=(model_mappings[1] if model_mappings else None),
            phase_centre=phase_centre,
        )
        for i in range(len(props[0])):
            flux_prop = list(props[0].items())
            results[heading]["flux"].append(flux_prop[i][-1])
        for i in range(len(props[1])):
            shape_prop = list(props[1].items())
            results[heading]["shape"].append(shape_prop[i][-1])
        for i in range(len(props[2])):
            pos_prop = list(props[2].items())
            results[heading]["position"].append(pos_prop[i][-1])
        for i in range(len(props[3])):
            no_match_prop1 = list(props[3].items())
            results[heading]["no_match1"].append(no_match_prop1[i][-1])
        for i in range(len(props[4])):
            no_match_prop2 = list(props[4].items())
            results[heading]["no_match2"].append(no_match_prop2[i][-1])
        for i in range(len(props[5])):
            no_match_prop2 = list(props[5].items())
            results[heading]["overlay"].append(no_match_prop2[i][-1])
        results[heading]["tolerance"] = tolerance
    if plot:
        flux_layout = _source_flux_plotter(
            results,
            models,
            units=units,
            prefix=prefix,
            plot_type=flux_plot,
            sigma_shade=flux_sigma_shade,
            titles=ftitles,
            xlabels=fxlabels,
            ylabels=fylabels,
            svg=svg,
            title_size=title_size,
            x_label_size=x_label_size,
            y_label_size=y_label_size,
            legend_size=legend_size,
            xmajor_size=xmajor_size,
            ymajor_size=ymajor_size,
            bar_size=bar_size,
            bar_major_size=bar_major_size,
            return_layout=combined_report,
            hide_large_flux_errors=hide_large_flux_errors,
        )
        position_layout = _source_astrometry_plotter(
            results,
            models,
            prefix=prefix,
            svg=svg,
            title_size=title_size,
            x_label_size=x_label_size,
            y_label_size=y_label_size,
            legend_size=legend_size,
            xmajor_size=xmajor_size,
            ymajor_size=ymajor_size,
            bar_size=bar_size,
            bar_major_size=bar_major_size,
            restored_image=restored_image,
            return_layout=combined_report,
        )
        if combined_report:
            tabs = []
            if flux_layout is not None:
                tabs.append(TabPanel(child=flux_layout, title="Flux"))
            if position_layout is not None:
                tabs.append(TabPanel(child=position_layout, title="Position"))
            if tabs:
                report_outfile = (
                    f"{prefix}-CrossMatchReport.html" if prefix else "CrossMatchReport.html"
                )
                output_file(report_outfile)
                save(Tabs(tabs=tabs), title=report_outfile)
                LOGGER.info("Saving combined flux+position report in {}".format(report_outfile))
    return results


def compare_residuals(
    residuals,
    skymodel=None,
    points=None,
    inline=False,
    area_factor=None,
    prefix=None,
    fov_factor=None,
    sort_by="distance",
    units="micro",
    title_size="14pt",
    xmajor_size="12pt",
    ymajor_size="12pt",
    legend_size="10pt",
    x_label_size="12pt",
    y_label_size="12pt",
    svg=False,
    ref_position=None,
    combined_report=False,
):
    # Check the reference position before any work, so a typo fails immediately
    # rather than after the plots have been computed.
    if ref_position is not None:
        for pair in residuals:
            for image in pair:
                with fitsio.open(image["path"]) as hdul:
                    header_wcs = WCS(hdul[0].header).celestial
                    _sky_to_pixel(header_wcs, ref_position, hdul[0].data, image["path"])
    if skymodel:
        res = _source_residual_results(residuals, skymodel, area_factor)
    else:
        res = _random_residual_results(residuals, points, fov_factor, area_factor)
    ratio_layout = _residual_plotter(
        residuals,
        results=res,
        points=points,
        inline=inline,
        prefix=prefix,
        units=units,
        sort_by=sort_by,
        title_size=title_size,
        legend_size=legend_size,
        xmajor_size=xmajor_size,
        ymajor_size=ymajor_size,
        x_label_size=x_label_size,
        y_label_size=y_label_size,
        svg=svg,
        return_layout=combined_report,
    )
    kind = "Source" if skymodel else "Random"
    cutouts_layout = _residual_cutouts(
        residuals,
        results=res if skymodel else None,
        outfile=f"{prefix}-{kind}ResidualCutouts.html" if prefix else f"{kind}ResidualCutouts.html",
        svg=svg,
        ref_position=ref_position,
        save_html=not combined_report,
    )
    if combined_report:
        tabs = []
        if ratio_layout is not None:
            tabs.append(TabPanel(child=ratio_layout, title="Noise ratio"))
        if cutouts_layout is not None:
            tabs.append(TabPanel(child=cutouts_layout, title="Cutouts"))
        if tabs:
            report = f"{prefix}-ResidualReport.html" if prefix else "ResidualReport.html"
            output_file(report)
            save(Tabs(tabs=tabs), title=report)
            LOGGER.info(f"Saving combined residual report in {report}")
    return res


def _residual_cutouts(residuals, results=None, outfile="ResidualCutouts.html", svg=False,
                      ref_position=None, save_html=True):
    """Side-by-side map and stamp grid for each residual pair.

    With a catalogue (results given) the stamps are the sources whose deepest negative
    changed most; without one, the biggest pixel changes anywhere. Either way both
    images must share a pixel grid, since everything here compares them pixel by pixel.
    """
    sections = []
    for i, pair in enumerate(residuals):
        path1, path2 = pair[0]["path"], pair[1]["path"]
        plane1, wcs1 = _image_plane(path1)
        plane2, wcs2 = _image_plane(path2)
        if not _same_pixel_grid(plane1.shape, wcs1, plane2.shape, wcs2):
            LOGGER.warning(
                f"Skipping cutouts for {path1} vs {path2}: the images are not on the same "
                "pixel grid (size, projection, reference pixel and pixel scale must all "
                "match). Regrid one onto the other to compare them pixel by pixel."
            )
            continue
        if results is not None:
            spots = _pick_source_spots(results[pair[0]["label"]], plane1.shape, wcs1)
        else:
            spots = _pick_pixel_changes(plane1, plane2, wcs1)
        reference = None
        if ref_position is not None:
            x, y = _sky_to_pixel(wcs1, ref_position, plane1, path1)
            _sky_to_pixel(wcs2, ref_position, plane2, path2)
            v1, v2 = float(plane1[y, x]), float(plane2[y, x])
            where = SkyCoord(*ref_position, unit="deg").to_string("hmsdms", sep=":", precision=0)
            reference = dict(x=x, y=y, tag="REF", name=where, v1=v1, v2=v2,
                             worse=_which_worse(v1, v2),
                             title=f"{where}   {v1 * 1e3:.2f} \u2192 {v2 * 1e3:.2f} mJy")
        label1 = os.path.basename(path1).split(".fits")[0]
        label2 = os.path.basename(path2).split(".fits")[0]
        heading = Div(text=f"<h2>{label1} vs {label2}</h2>")
        sections += [heading, _cutouts_layout(plane1, plane2, spots, "1: " + label1,
                                              "2: " + label2, reference=reference)]
        if svg:
            stem = outfile.replace(".html", f"_{i}" if len(residuals) > 1 else "")
            floor = -_map_threshold(plane1, plane2)
            if _save_map_svg(plane1, plane2, spots, "1: " + label1, "2: " + label2,
                             f"{stem}_map.svg", reference=reference):
                LOGGER.info(f"Saving side-by-side SVG {stem}_map.svg")
            if _save_cutouts_svg(plane1, plane2, spots, floor, f"{stem}.svg",
                                 reference=reference):
                LOGGER.info(f"Saving cutout grid SVG {stem}.svg")
    if not sections:
        return None
    layout = column(*sections)
    if save_html:
        output_file(outfile)
        save(layout, title=outfile)
        LOGGER.info(f"Saving residual cutouts {outfile}")
    return layout


def targets_not_matching(sources1, sources2, matched_names, flux_units="milli"):
    """Plot model-model fluxes from lsm.html/txt models

    Parameters
    ----------
    sources1: list
        List of sources from model 1
    sources2: list
        List of sources Sources from model 2
    matched_names: dict
        Dict of names from model 2 that matched that of model 1
    flux_units: str
        Units of flux density for tabulated values

    Returns
    -------
    target_no_match1: dict
        Sources from model 1 that have no match in model 2
    target_no_match2: dict
        Sources from model 2 that have no match in model 1

    """
    deci = DECIMALS  # round off to this decimal places
    units = flux_units
    targets_not_matching_a = dict()
    targets_not_matching_b = dict()
    for s1 in sources1:
        if s1.name not in matched_names.keys():
            props1 = [
                s1.name,
                round(s1.flux.I * FLUX_UNIT_SCALER[units][0], deci),
                round(s1.flux.I_err * FLUX_UNIT_SCALER[units][0], deci) if s1.flux.I_err else None,
                unwrap(round(rad2deg(s1.pos.ra), deci)),
                f"{rad2deg(s1.pos.ra_err):.{deci}e}" if s1.pos.ra_err else None,
                round(rad2deg(s1.pos.dec), deci),
                f"{rad2deg(s1.pos.dec_err):.{deci}e}" if s1.pos.dec_err else None,
            ]
            targets_not_matching_a[s1.name] = props1
    for s2 in sources2:
        if s2.name not in matched_names.values():
            props2 = [
                s2.name,
                round(s2.flux.I * FLUX_UNIT_SCALER[units][0], deci),
                round(s2.flux.I_err * FLUX_UNIT_SCALER[units][0], deci) if s2.flux.I_err else None,
                unwrap(round(rad2deg(s2.pos.ra), deci)),
                f"{rad2deg(s2.pos.ra_err):.{deci}e}" if s2.pos.ra_err else None,
                round(rad2deg(s2.pos.dec), deci),
                f"{rad2deg(s2.pos.dec_err):.{deci}e}" if s2.pos.dec_err else None,
            ]
            targets_not_matching_b[s2.name] = props2
    return targets_not_matching_a, targets_not_matching_b


def get_source_overlay(sources1, sources2):
    """Get source from models compare for overlay"""
    sources = dict()
    for s1 in sources1:
        props1 = [
            s1.name,
            s1.flux.I,
            s1.flux.I_err,
            s1.pos.ra,
            s1.pos.ra_err,
            s1.pos.dec,
            s1.pos.dec_err,
            1,
        ]
        sources[s1.name + "-1"] = props1
    LOGGER.info("Model 1 source: {}".format(len(sources1)))
    for s2 in sources2:
        props2 = [
            s2.name,
            s2.flux.I,
            s2.flux.I_err,
            s2.pos.ra,
            s2.pos.ra_err,
            s2.pos.dec,
            s2.pos.dec_err,
            2,
        ]
        sources[s2.name + "-2"] = props2
    LOGGER.info("Model 2 source: {}".format(len(sources2)))
    return sources


def plot_photometry(
    models,
    label=None,
    tolerance=1.0,
    phase_centre=None,
    all_sources=False,
    flux_plot="log",
    off_axis=None,
    shape_limit=16.0,
):
    """Plot model-model fluxes from lsm.html/txt models

    Parameters
    ----------
    models : dict
        Tigger/text formatted model files e.g {model1: model2}.
    label : str
        Use this label instead of the FITS image path when saving data.
    tolerance: float
        Radius around the source to be cross matched (in arcsec).
    phase_centre : str
        Phase centre of catalog (if not already embeded)
    all_source: bool
        Compare all sources in the catalog (else only point-like source)

    """
    _models = []
    i = 0
    for model1, model2 in models.items():
        _models.append(
            [
                dict(label="{}-model_a_{}".format(label, i), path=model1),
                dict(label="{}-model_b_{}".format(label, i), path=model2),
            ]
        )
        i += 1
    results = compare_models(
        _models, tolerance=tolerance, plot=False, all_sources=all_sources, off_axis=off_axis
    )
    _source_flux_plotter(results, _models, inline=True, plot_type=flux_plot)


def plot_astrometry(
    models,
    label=None,
    tolerance=1.0,
    phase_centre=None,
    all_sources=False,
    off_axis=None,
    restored_image=None,
):
    """Plot model-model positions from lsm.html/txt models

    Parameters
    ----------
    models : dict
        Tigger/text formatted model files e.g {model1: model2}.
    label : str
        Use this label instead of the FITS image path when saving data.
    tolerance: float
        Radius around the source to be cross matched.
    phase_centre : str
        Phase centre of catalog (if not already embeded)
    all_source: bool
        Compare all sources in the catalog (else only point-like source)
    restored_image : str
        Path to restored FITS image to overlay as background in catalog overlay plot

    """
    _models = []
    i = 0
    for model1, model2 in models.items():
        _models.append(
            [
                dict(label="{}-model_a_{}".format(label, i), path=model1),
                dict(label="{}-model_b_{}".format(label, i), path=model2),
            ]
        )
        i += 1
    results = compare_models(
        _models,
        tolerance=tolerance,
        plot=False,
        all_sources=all_sources,
        off_axis=off_axis,
        restored_image=restored_image,
    )
    _source_astrometry_plotter(results, _models, inline=True, restored_image=restored_image)


def plot_residuals_noise(res_noise_images, skymodel=None, label=None, area_factor=2.0, points=100):
    """Plot residual-residual or noise data

    Parameters
    ----------
    res_noise_images: dict
        Dictionary of residual images to plot {res1.fits: res2.fits}.
    skymodel: file
        Skymodel file to locate on source residuals (lsm.html/txt)
    label : str
        Use this label instead of the FITS image path when saving data.
    area_factor : float
        Factor to multiply the beam area.
    points: int
        Number of data point to generate in case of random residuals.

    """
    _residual_images = []
    i = 0
    for res1, res2 in res_noise_images.items():
        _residual_images.append(
            [
                dict(label="{}-res_a_{}".format(label, i), path=res1),
                dict(label="{}-res_b_{}".format(label, i), path=res2),
            ]
        )
        i += 1
    compare_residuals(_residual_images, skymodel, points, True, area_factor)


def _source_flux_plotter(
    results,
    all_models,
    inline=False,
    units="milli",
    prefix=None,
    plot_type="log",
    sigma_shade=False,
    titles=None,
    svg=False,
    xlabels=None,
    ylabels=None,
    title_size="16pt",
    x_label_size="12pt",
    y_label_size="12pt",
    legend_size="10pt",
    xmajor_size="8pt",
    ymajor_size="8pt",
    bar_size="12pt",
    bar_major_size="8pt",
    return_layout=False,
    hide_large_flux_errors=False,
):
    """Plot flux results and save output as html file.

    Parameters
    ----------
    results : dict
        Structured output results.
    models : list
        Tigger/text formatted model files.
        e.g. [[{'label': 'model_a_1', 'path': 'point_skymodel1.txt'},
               {'label': 'model_b_1', 'path': 'point_skymodel1.lsm.html'}]]
    inline : bool
        Allow inline plotting inside a notebook.
    units : str
        Data points and axis label units
    plot_type: str
        The type of output flux comparison plot (options:log,snr,inout)
    prefix : str
        Prefix for output htmls
    fxlabels : str[]
        X-axis labels for the flux comparison plots
    fylabels : str[]
        Y-axis labels for the flux comparison plots
    fylabels : str[]
        Title labels for the flux comparison plots
    title_size : str
        Title label size for the flux comparison plots
    x_label_size : str
        X-axis  label size for the flux comparison plots
    y_label_size : str
        Y-axis label size for the flux comparison plots
    legend_size : str
        Legend label size for the flux comparison plots
    xmajor_size : str
        X-axis major label size for the flux comparison plots
    ymajor_size : str
        Y-axis major label size for the flux comparison plots
    bar_size : str
        Colorbar text font size
    bar_major_size : str
        Colorbar major axis text font size
    svg : bool
        Whether to save svg plots in addition to the standard html
    return_layout : bool
        Return the built Bokeh layout instead of saving it to its own
        html file (used to combine flux+position into one report).
    hide_large_flux_errors : bool
        Skip drawing the error-bar segment (data point itself still
        shown) for any point whose flux error exceeds its own flux
        value. On a log-scaled axis such a segment's lower bound clamps
        to a near-zero epsilon, stretching across the whole visible
        decade range and distorting both the plot and its auto-ranged
        axis. Does not affect the fit, the weighted regression already
        down-weights these points on its own.
    """
    if prefix:
        outfile = f"{prefix}-FluxOffset.html"
    else:
        outfile = "FluxOffset.html"
    if not return_layout:
        output_file(outfile)
    flux_plot_list = []
    for pair, model_pair in enumerate(all_models):
        heading = model_pair[0]["label"]
        name_labels = []
        flux_in_data = []
        flux_out_data = []
        source_scale = []
        positions_in_out = []
        flux_in_err_data = []
        flux_out_err_data = []
        phase_centre_dist = []
        no_match1 = results[heading]["no_match1"]
        no_match2 = results[heading]["no_match2"]
        for n in range(len(results[heading]["flux"])):
            flux_out_data.append(results[heading]["flux"][n][0])
            flux_out_err_data.append(results[heading]["flux"][n][1])
            flux_in_data.append(results[heading]["flux"][n][2])
            flux_in_err_data.append(results[heading]["flux"][n][3])
            name_labels.append(results[heading]["flux"][n][4])
            phase_centre_dist.append(results[heading]["position"][n][3])
            positions_in_out.append(results[heading]["position"][n][7])
            source_scale.append(results[heading]["shape"][n][3])
        if len(flux_in_data) > 1:
            # Error lists (large_* are for the sub-set whose error exceeds
            # its own value, kept as a separate, independently
            # click-to-hide legend entry, not dropped)
            err_xs1 = []
            err_ys1 = []
            err_xs2 = []
            err_ys2 = []
            large_err_xs1 = []
            large_err_ys1 = []
            large_err_xs2 = []
            large_err_ys2 = []
            model_1_name = _catalog_display_name(model_pair[0]["path"])
            model_2_name = _catalog_display_name(model_pair[1]["path"])
            # Format data points value to a readable units
            # and select type of comparison plot
            x = np.array(flux_in_data, dtype=float) * FLUX_UNIT_SCALER[units][0]
            y = np.array(flux_out_data, dtype=float) * FLUX_UNIT_SCALER[units][0]
            xerr = np.array(flux_in_err_data, dtype=float)
            yerr = np.array(flux_out_err_data, dtype=float)
            xerr = np.nan_to_num(xerr, nan=0.0, posinf=0.0, neginf=0.0)
            yerr = np.nan_to_num(yerr, nan=0.0, posinf=0.0, neginf=0.0)
            xerr = np.where(xerr > 0.0, xerr, 0.0) * FLUX_UNIT_SCALER[units][0]
            yerr = np.where(yerr > 0.0, yerr, 0.0) * FLUX_UNIT_SCALER[units][0]
            if plot_type == "inout":
                x1 = x
                y1 = y
                xerr1 = xerr
                yerr1 = yerr
                axis_labels = [
                    f"{model_1_name} S1 ({FLUX_UNIT_SCALER[units][1]})"
                    if not xlabels
                    else xlabels[pair],
                    f"{model_2_name} S2 ({FLUX_UNIT_SCALER[units][1]})"
                    if not ylabels
                    else ylabels[pair],
                ]
            elif plot_type == "log":
                epsilon = np.finfo(float).eps
                x_safe = np.clip(x, epsilon, None)
                y_safe = np.clip(y, epsilon, None)
                x1 = x_safe
                y1 = y_safe
                xerr1 = xerr
                yerr1 = yerr
                axis_labels = [
                    f"S1: {model_1_name} ({FLUX_UNIT_SCALER[units][1]})"
                    if not xlabels
                    else xlabels[pair],
                    f"S2: {model_2_name} ({FLUX_UNIT_SCALER[units][1]})"
                    if not ylabels
                    else ylabels[pair],
                ]
            elif plot_type == "snr":
                epsilon = np.finfo(float).eps
                x_safe = np.clip(x, epsilon, None)
                y_safe = np.clip(y, epsilon, None)
                x1 = np.log(x_safe)
                y1 = x / y
                xerr1 = xerr
                yerr1 = yerr
                axis_labels = [
                    "log S1" if not xlabels else xlabels[pair],
                    "S1/S2" if not ylabels else ylabels[pair],
                ]
            # RA and Dec with a cross-match in deg:arcmin:arcsec
            position_ra_dec = [(deg2ra(ra), deg2dec(dec)) for (ra, dec) in positions_in_out]
            # Phase centre distance in degree
            # phase_centre_dist may contain None values when phase centre is
            # unspecified; filter those out for color mapping and avoid
            # creating a colorbar when we don't have valid distances.
            valid_z = [v for v in phase_centre_dist if v is not None]
            if len(valid_z) > 0:
                z = np.array(phase_centre_dist, dtype=float) / 3600.0
                has_phase_dist = True
            else:
                # fallback: create zero-array so plotting still works, but
                # mark that we must not create a colorbar
                z = np.zeros(len(phase_centre_dist))
                has_phase_dist = False
            # Compute some fit stats of the two models being compared.
            # Weighted by flux error (see _weighted_linregress) rather than
            # scipy.stats.linregress's plain OLS, otherwise the many
            # faint/noisy points (which also tend to include the outliers)
            # count equally with the few precise bright ones and can drag
            # the fit away from the true 1:1 relation.
            if plot_type in ["log", "inout"]:
                if plot_type == "log":
                    log_x1 = np.log10(x1)
                    log_y1 = np.log10(y1)
                    flux_MSE = mean_squared_error(log_x1, log_y1)
                    # propagate linear-space flux errors into log10 space:
                    # d(log10(v))/dv = 1/(v * ln(10))
                    log_xerr1 = xerr1 / (x1 * np.log(10.0))
                    log_yerr1 = yerr1 / (y1 * np.log(10.0))
                    reg1 = _weighted_linregress(log_x1, log_y1, log_xerr1, log_yerr1)
                else:
                    flux_MSE = mean_squared_error(x1, y1)
                    reg1 = _weighted_linregress(x1, y1, xerr1, yerr1)
                flux_R_score = reg1.rvalue
            elif plot_type in ["snr"]:
                reg1 = _weighted_linregress(x1, y1, xerr1, yerr1)
                mean_val = np.mean(y1)
                median = np.median(y1)
                std_val = np.std(y1)
                mad_val = scipy.stats.median_abs_deviation(y1)
                max_val = y1.max()
                min_val = y1.min()
            # Count of sources whose flux error exceeds its own value on
            # either axis (same condition used to route them into the
            # separate "Errors (>100%)" legend group below), lets a
            # reader see at a glance whether this pair had any without
            # needing to inspect the plot itself.
            n_large_flux_error = int(np.sum((xerr1 >= x1) | (yerr1 >= y1)))
            # Table with stats data
            deci = DECIMALS  # Round off to this decimal places
            cols = ["Stats", "Value"]
            if plot_type in ["log", "inout"]:
                if plot_type == "log":
                    stats = {
                        "Stats": [
                            "Slope",
                            "Intercept (log10)",
                            "RMS_Error (log10)",
                            "R2",
                            "Errors >100%",
                        ],
                        "Value": [
                            f"{reg1.slope:.{deci}f}",
                            f"{reg1.intercept:.{deci}f}",
                            f"{np.sqrt(flux_MSE):.{deci}e}",
                            f"{flux_R_score:.{deci}f}",
                            f"{n_large_flux_error}",
                        ],
                    }
                else:
                    stats = {
                        "Stats": [
                            "Slope",
                            f"Intercept ({FLUX_UNIT_SCALER[units][1]})",
                            f"RMS_Error ({FLUX_UNIT_SCALER[units][1]})",
                            "R2",
                            "Errors >100%",
                        ],
                        "Value": [
                            f"{reg1.slope:.{deci}f}",
                            f"{reg1.intercept:.{deci}f}",
                            f"{np.sqrt(flux_MSE):.{deci}e}",
                            f"{flux_R_score:.{deci}f}",
                            f"{n_large_flux_error}",
                        ],
                    }
            elif plot_type in ["snr"]:
                stats = {
                    "Stats": ["MAX", "MIN", "MEAN", "MAD", "MEDIAN", "STD"],
                    "Value": [
                        f"{max_val:.{deci}f}",
                        f"{min_val:.{deci}f}",
                        f"{mean_val:.{deci}f}",
                        f"{mad_val:.{deci}f}",
                        f"{median:.{deci}f}",
                        f"{std_val:.{deci}f}",
                    ],
                }
            # Create additional feature on the plot such as hover, display text
            TOOLS = "crosshair,pan,wheel_zoom,box_zoom,reset,hover,save"
            source = ColumnDataSource(
                data=dict(
                    flux_1=x,
                    flux_2=y,
                    plot_flux_1=x1,
                    plot_flux_2=y1,
                    flux_1_err=xerr1,
                    flux_2_err=yerr1,
                    phase_centre_dist=z,
                    ra_dec=position_ra_dec,
                    label=name_labels,
                )
            )
            text = "Flux Offset" if not titles else titles[pair]
            # Create a plot object
            if plot_type == "log":
                x_axis_type = "log"
                y_axis_type = "log"
            else:
                x_axis_type = "auto"
                y_axis_type = "auto"
            plot_flux = figure(
                title=text,
                x_axis_label=axis_labels[0],
                y_axis_label=axis_labels[1],
                tools=TOOLS,
                x_axis_type=x_axis_type,
                y_axis_type=y_axis_type,
            )
            # Plot title font sizes
            plot_flux.title.text_font_size = title_size
            plot_flux.xaxis.axis_label_text_font_size = x_label_size
            plot_flux.yaxis.axis_label_text_font_size = y_label_size
            plot_flux.xaxis.major_label_text_font_size = xmajor_size
            plot_flux.yaxis.major_label_text_font_size = ymajor_size
            # Create a color bar and size objects
            color_bar_height = 100
            if has_phase_dist:
                mapper_opts = dict(palette="Plasma11", low=min(z), high=max(z))
                flux_mapper = LinearColorMapper(**mapper_opts)
                color_bar = ColorBar(
                    color_mapper=flux_mapper,
                    ticker=plot_flux.xaxis.ticker,
                    formatter=plot_flux.xaxis.formatter,
                    title=30 * "\t" + "Distance off-axis (deg)",
                    title_text_font_size=bar_size,
                    title_text_align="center",
                    major_label_text_font_size=bar_major_size,
                    orientation="horizontal",
                    title_standoff=10,
                )
            else:
                color_bar = None
                flux_mapper = None
            # color_bar_plot = figure(title="Distance off-axis (deg)",
            # title_location="below",
            # height=color_bar_height,
            # toolbar_location=None,
            # outline_line_color='red',
            # min_border=0)
            # color_bar_plot.title.text_font_size = '20pt'
            # Get errors from the input/output fluxes
            for xval, yval, xerr, yerr in zip(
                x1,
                y1,
                np.array(flux_in_err_data) * FLUX_UNIT_SCALER[units][0],
                np.array(flux_out_err_data) * FLUX_UNIT_SCALER[units][0],
            ):
                # An error bigger than the value itself clamps to ~0 on a
                # log-scaled axis, stretching the segment across the whole
                # visible decade range and distorting the plot. Route
                # those into a separate, independently click-to-hide
                # legend group rather than dropping them.
                x_is_large = xerr >= xval
                y_is_large = yerr >= yval
                if plot_type == "log":
                    x_seg = (max(xval - xerr, epsilon), xval + xerr)
                    y_seg = (max(yval - yerr, epsilon), yval + yerr)
                else:
                    x_seg = (xval - xerr, xval + xerr)
                    y_seg = (yval - yerr, yval + yerr)
                if x_is_large:
                    large_err_xs1.append(x_seg)
                    large_err_ys1.append((yval, yval))
                else:
                    err_xs1.append(x_seg)
                    err_ys1.append((yval, yval))
                if y_is_large:
                    large_err_xs2.append((xval, xval))
                    large_err_ys2.append(y_seg)
                else:
                    err_xs2.append((xval, xval))
                    err_ys2.append(y_seg)
            # Create S2plot object for errors
            error1_plot = plot_flux.multi_line(err_xs1, err_ys1, legend_label="Errors", color="red")
            error2_plot = plot_flux.multi_line(err_xs2, err_ys2, legend_label="Errors", color="red")
            # Errors bigger than their own value get their own legend
            # entry (a different color, orange), independently
            # click-to-hide via the legend (click_policy="hide" below),
            # not dropped. hide_large_flux_errors only controls whether
            # this group starts hidden or visible; the point itself is
            # always plotted either way. Bokeh adds a legend entry even
            # for a glyph with zero data, so only create it when there's
            # actually at least one such point, otherwise every plot
            # would show a stray, always-empty toggle.
            if large_err_xs1 or large_err_xs2:
                large_error1_plot = plot_flux.multi_line(
                    large_err_xs1, large_err_ys1, legend_label="Errors (>100%)", color="orange"
                )
                large_error2_plot = plot_flux.multi_line(
                    large_err_xs2, large_err_ys2, legend_label="Errors (>100%)", color="orange"
                )
                large_error1_plot.visible = not hide_large_flux_errors
                large_error2_plot.visible = not hide_large_flux_errors
                large_error1_plot.hover_glyph = None
                large_error2_plot.hover_glyph = None
            # Disable hover on error bars
            error1_plot.hover_glyph = None
            error2_plot.hover_glyph = None
            # Create a plot object for a Fit
            if plot_type == "inout":
                fit_points = 100
                slope = reg1.slope
                intercept = reg1.intercept
                fit_xs = np.linspace(0 if 0 < min(x1) else min(x1), max(x1), fit_points)
                fit_ys = slope * fit_xs + intercept
                if sigma_shade:
                    # +/-1 sigma band = error-weighted RMS scatter of the
                    # data around the fit (see _weighted_linregress), drawn
                    # first so the fit line renders on top of it.
                    plot_flux.varea(
                        x=fit_xs,
                        y1=fit_ys - reg1.sigma,
                        y2=fit_ys + reg1.sigma,
                        fill_color="blue",
                        fill_alpha=0.15,
                        legend_label="1σ",
                    )
                # Regression fit plot
                fit = plot_flux.line(fit_xs, fit_ys, legend_label="Fit", color="blue")
                # Create a plot object for I_out = I_in line .i.e. Perfect match
                min_val = min(x1) if min(x1) < min(y1) else min(y1)
                max_val = max(y1) if max(y1) > max(x1) else max(x1)
                equal = plot_flux.line(
                    np.array([0 if 0 < min_val else min_val, max_val]),
                    np.array([0 if 0 < min_val else min_val, max_val]),
                    legend_label="S1=S2",
                    line_dash="dashed",
                    color="gray",
                )
            elif plot_type == "snr":
                fit_points = 100
                # Regression fit plot
                min_val = min(x1) if max(x1) < 0 else 0
                max_val = max(x1)
                # Create a plot object for I_out = I_in line .i.e. Perfect match
                equal = plot_flux.line(
                    np.array([min_val, max_val]),
                    np.array([1, 1]),
                    legend_label="S1/S2=1",
                    line_dash="dashed",
                    color="gray",
                )
            elif plot_type == "log":
                fit_points = 100
                min_val = min(x1) if min(x1) < min(y1) else min(y1)
                max_val = max(y1) if max(y1) > max(x1) else max(x1)
                # Regression fit plot
                fit_xs = np.geomspace(min_val, max_val, fit_points)
                fit_ys = np.power(10.0, reg1.intercept) * np.power(fit_xs, reg1.slope)
                if sigma_shade:
                    # reg1.sigma is in log10(y) space here (the fit itself
                    # was done in log space), a band that's additive in
                    # log-space is multiplicative in linear space.
                    shade_factor = np.power(10.0, reg1.sigma)
                    plot_flux.varea(
                        x=fit_xs,
                        y1=fit_ys / shade_factor,
                        y2=fit_ys * shade_factor,
                        fill_color="blue",
                        fill_alpha=0.15,
                        legend_label="1σ",
                    )
                fit = plot_flux.line(fit_xs, fit_ys, legend_label="Fit", color="blue")
                # Create a plot object for I_out = I_in line .i.e. Perfect match
                equal = plot_flux.line(
                    np.array([min_val, max_val]),
                    np.array([min_val, max_val]),
                    legend_label="log(S1)=log(S2)",
                    line_dash="dashed",
                    color="gray",
                )
            # Create a plot object for the data points
            data = plot_flux.scatter(
                "plot_flux_1",
                "plot_flux_2",
                name="data",
                legend_label="Data",
                size=7,
                source=source,
                line_color=None,
                fill_color=(
                    {"field": "phase_centre_dist", "transform": flux_mapper}
                    if flux_mapper is not None
                    else "navy"
                ),
            )
            source = ColumnDataSource(data=stats)
            columns = [TableColumn(field=x, title=x.capitalize()) for x in cols]
            dtab = DataTable(
                source=source, columns=columns, width=500, max_width=550, height=100, max_height=150
            )
            table_title = Div(text="Cross Matching Statistics")
            table_title.align = "center"
            stats_table = column([table_title, dtab])
            # Table with no match data1
            _fu = FLUX_UNIT_SCALER[units][1]
            cols1 = [
                "Source",
                "Flux [%s]" % _fu,
                "Flux_err [%s]" % _fu,
                "RA",
                "RA_err ['']",
                "DEC",
                "DEC_err ['']",
            ]
            stats1 = {
                "Source": [s[0] for s in no_match1],
                "Flux [%s]" % _fu: [s[1] for s in no_match1],
                "Flux_err [%s]" % _fu: [s[2] for s in no_match1],
                "RA": [deg2ra(s[3], deci) for s in no_match1],
                "RA_err ['']": [round(deg2arcsec(s[4] if s[4] else 0), deci) for s in no_match1],
                "DEC": [deg2dec(s[5], deci) for s in no_match1],
                "DEC_err ['']": [round(deg2arcsec(s[6] if s[6] else 0), deci) for s in no_match1],
            }
            source1 = ColumnDataSource(data=stats1)
            columns1 = [TableColumn(field=x, title=x.capitalize()) for x in cols1]
            dtab1 = DataTable(
                source=source1,
                columns=columns1,
                width=500,
                max_width=550,
                height=150,
                max_height=200,
            )
            table_title1 = Div(text=f"Non-matching sources from {model_1_name}")
            table_title1.align = "center"
            stats_table1 = column([table_title1, dtab1])
            # Table with no match data1
            cols2 = [
                "Source",
                "Flux [%s]" % _fu,
                "Flux_err [%s]" % _fu,
                "RA",
                "RA_err ['']",
                "DEC",
                "DEC_err ['']",
            ]
            stats2 = {
                "Source": [s[0] for s in no_match2],
                "Flux [%s]" % _fu: [s[1] for s in no_match2],
                "Flux_err [%s]" % _fu: [s[2] for s in no_match2],
                "RA": [deg2ra(s[3], deci) for s in no_match2],
                "RA_err ['']": [round(deg2arcsec(s[4] if s[4] else 0), deci) for s in no_match2],
                "DEC": [deg2dec(s[5], deci) for s in no_match2],
                "DEC_err ['']": [round(deg2arcsec(s[6] if s[6] else 0), deci) for s in no_match2],
            }
            source2 = ColumnDataSource(data=stats2)
            columns2 = [TableColumn(field=x, title=x.capitalize()) for x in cols2]
            dtab2 = DataTable(
                source=source2,
                columns=columns2,
                width=500,
                max_width=550,
                height=150,
                max_height=200,
            )
            table_title2 = Div(text=f"Non-matching sources from {model_2_name}")
            table_title2.align = "center"
            stats_table2 = column([table_title2, dtab2])
            # Attaching the hover object with labels
            hover = plot_flux.select(dict(type=HoverTool))
            hover.renderers = [data]
            hover.tooltips = OrderedDict(
                [
                    ("source", "(@label)"),
                    ("(S1,S2)", "(@flux_1, @flux_2)"),
                    ("(S_err1, S_err2)", " (@flux_1_err, @flux_2_err)"),
                    ("(RA,DEC)", "@ra_dec"),
                    ("Distance off-axis", "@phase_centre_dist"),
                ]
            )
            # Legend position, size and title align
            plot_flux.legend.location = "top_left"
            plot_flux.legend.label_text_font_size = legend_size
            plot_flux.title.align = "center"
            plot_flux.legend.click_policy = "hide"
            # Colorbar position (only when we have a colour bar to place)
            if color_bar is not None:
                plot_flux.add_layout(color_bar, "below")
            # color_bar_plot.add_layout(color_bar, "below")
            # color_bar_plot.title.align = "center"
            # Append all plots
            flux_plot_list.append(
                column(row(plot_flux, column(stats_table, stats_table1, stats_table2)))
            )
        else:
            LOGGER.warn("No photometric plot created for {}".format(model_pair[1]["path"]))
    if flux_plot_list:
        # Make the plots in a column layout
        flux_plots = column(flux_plot_list)
        if svg:
            plot_flux.output_backend = "svg"
            svg_prefix = ".".join(outfile.split(".")[:-1])
            export_svgs(flux_plots, filename=f"{svg_prefix}.svg")
        if return_layout:
            return flux_plots
        # Save the plot (html)
        save(flux_plots, title=outfile)
        LOGGER.info("Saving photometry comparisons in {}".format(outfile))
    return None


def _source_astrometry_plotter(
    results,
    all_models,
    inline=False,
    units="",
    prefix=None,
    svg=False,
    title_size="16pt",
    x_label_size="12pt",
    y_label_size="12pt",
    legend_size="10pt",
    xmajor_size="12pt",
    ymajor_size="12pt",
    bar_size="8pt",
    bar_major_size="8pt",
    restored_image=None,
    return_layout=False,
):
    """Plot astrometry results and save output as html file.

    Parameters
    ----------
    results: dict
        Structured output results.
    models : list
        Tigger/text formatted model files.
        e.g. [[{'label': 'model_a_1', 'path': 'point_skymodel1.txt'},
               {'label': 'model_b_1', 'path': 'point_skymodel1.lsm.html'}]]
    inline : bool
        Allow inline plotting inside a notebook.
    units : str
        Data points and axis label units
    prefix : str
        Prefix for output htmls
    svg : bool
        Whether to save svg plots in addition to the standard html
    title_size : str
        Title label size for the flux comparison plots
    x_label_size : str
        X-axis  label size for the flux comparison plots
    y_label_size : str
        Y-axis label size for the flux comparison plots
    legend_size : str
        Legend label size for the flux comparison plots
    xmajor_size : str
        X-axis major label size for the flux comparison plots
    ymajor_size : str
        Y-axis major label size for the flux comparison plots
    bar_size : str
        Colorbar text font size
    bar_major_size : str
        Colorbar major axis text font size
    restored_image : str
        Path to restored FITS image to overlay as background in catalog overlay plot

    """
    if prefix:
        outfile = f"{prefix}-PositionOffset.html"
    else:
        outfile = "PositionOffset.html"
    if not return_layout:
        output_file(outfile)
    position_plot_list = []
    for model_pair in all_models:
        RA_offset = []
        RA_err = []
        DEC_offset = []
        DEC_err = []
        source_labels = []
        flux_in_data = []
        flux_out_data = []
        delta_pos_data = []
        positions_in_out = []
        phase_centre_dist = []
        heading = model_pair[0]["label"]
        overlays = results[heading]["overlay"]
        tolerance = results[heading]["tolerance"]
        for n in range(len(results[heading]["flux"])):
            flux_out_data.append(results[heading]["flux"][n][0])
            delta_pos_data.append(results[heading]["position"][n][0])
            RA_offset.append(results[heading]["position"][n][1])
            DEC_offset.append(results[heading]["position"][n][2])
            phase_centre_dist.append(results[heading]["position"][n][3])
            flux_in_data.append(results[heading]["position"][n][4])
            RA_err.append(results[heading]["position"][n][5])
            DEC_err.append(results[heading]["position"][n][6])
            positions_in_out.append(results[heading]["position"][n][7])
            source_labels.append(results[heading]["position"][n][8])
        # Compute some stats of the two models being compared
        if len(flux_in_data) > 1:
            model_1_name = _catalog_display_name(model_pair[0]["path"])
            model_2_name = _catalog_display_name(model_pair[1]["path"])
            RA_mean = np.mean(RA_offset)
            DEC_mean = np.mean(DEC_offset)
            r1, r2 = np.array(RA_offset).std(), np.array(DEC_offset).std()
            # Generate data for a sigma circle around data points
            fit_points = 100
            pi, cos, sin = np.pi, np.cos, np.sin
            theta = np.linspace(0, 2.0 * pi, fit_points)
            x1 = RA_mean + (r1 * cos(theta))
            y1 = DEC_mean + (r2 * sin(theta))
            # Get the number of sources recovered and within 1 sigma
            recovered_sources = len(DEC_offset)
            one_sigma_sources = len(
                [
                    (ra_off, dec_off)
                    for ra_off, dec_off in zip(RA_offset, DEC_offset)
                    if abs(ra_off) <= max(abs(x1)) and abs(dec_off) <= max(abs(y1))
                ]
            )
            # Format data list into numpy arrays
            x_ra = np.array(RA_offset)
            y_dec = np.array(DEC_offset)
            x_ra_err = np.array(RA_err)
            y_dec_err = np.array(DEC_err)
            # TODO: Use flux as a radius dimension
            flux_in_mjy = np.array(flux_in_data) * FLUX_UNIT_SCALER["milli"][0]
            flux_out_mjy = np.array(flux_out_data) * FLUX_UNIT_SCALER["milli"][0]
            valid_z = [v for v in phase_centre_dist if v is not None]
            if len(valid_z) > 0:
                z = np.array(phase_centre_dist, dtype=float) / 3600.0  # For color
                has_phase_dist = True
            else:
                z = np.zeros(len(phase_centre_dist))
                has_phase_dist = False
            # RA and Dec with a cross-match in deg:arcmin:arcsec
            position_ra_dec = [(deg2ra(ra), deg2dec(dec)) for (ra, dec) in positions_in_out]
            # Create additional feature on the plot such as hover, display text
            TOOLS = "crosshair,pan,wheel_zoom,box_zoom,reset,hover,save"
            source = ColumnDataSource(
                data=dict(
                    ra_offset=x_ra,
                    ra_err=x_ra_err,
                    dec_offset=y_dec,
                    dec_err=y_dec_err,
                    ra_dec=position_ra_dec,
                    phase_centre_dist=z,
                    flux_s1=flux_in_mjy,
                    flux_s2=flux_out_mjy,
                    label=source_labels,
                )
            )
            # Create a plot object
            plot_position = figure(
                title="Position Offset",
                x_axis_label="RA offset ({:s})".format(POSITION_UNIT_SCALER["arcsec"][1]),
                y_axis_label="DEC offset ({:s})".format(POSITION_UNIT_SCALER["arcsec"][1]),
                tools=TOOLS,
            )
            plot_position.title.text_font_size = title_size
            plot_position.xaxis.axis_label_text_font_size = x_label_size
            plot_position.yaxis.axis_label_text_font_size = y_label_size
            # Create an image overlay
            s1_ra_rad = [src[3] for src in overlays if src[-1] == 1]
            s1_ra_deg = [unwrap(rad2deg(s_ra)) for s_ra in s1_ra_rad]
            s1_dec_rad = [src[5] for src in overlays if src[-1] == 1]
            s1_dec_deg = [rad2deg(s_dec) for s_dec in s1_dec_rad]
            # ra_err/dec_err can be None (dropped on a Tigger save/reload
            # round-trip), treat as 0.0 rather than crash.
            s1_ra_err = [rad2deg((src[4] or 0.0) * 3600.0) for src in overlays if src[-1] == 1]
            s1_dec_err = [rad2deg((src[6] or 0.0) * 3600.0) for src in overlays if src[-1] == 1]
            s1_labels = [src[0] for src in overlays if src[-1] == 1]
            s1_flux = [src[1] for src in overlays if src[-1] == 1]
            s2_ra_rad = [src[3] for src in overlays if src[-1] == 2]
            s2_ra_deg = [unwrap(rad2deg(s_ra)) for s_ra in s2_ra_rad]
            s2_dec_rad = [src[5] for src in overlays if src[-1] == 2]
            s2_dec_deg = [rad2deg(s_dec) for s_dec in s2_dec_rad]
            s2_ra_err = [rad2deg((src[4] or 0.0) * 3600.0) for src in overlays if src[-1] == 2]
            s2_dec_err = [rad2deg((src[6] or 0.0) * 3600.0) for src in overlays if src[-1] == 2]
            s2_labels = [src[0] for src in overlays if src[-1] == 2]
            s2_flux = [src[1] for src in overlays if src[-1] == 2]
            overlay_source1 = ColumnDataSource(
                data=dict(
                    ra1=s1_ra_deg,
                    dec1=s1_dec_deg,
                    str_ra1=[deg2ra(_s1_radeg) for _s1_radeg in s1_ra_deg],
                    str_dec1=[deg2dec(_s1_decdeg) for _s1_decdeg in s1_dec_deg],
                    ra_err1=s1_ra_err,
                    dec_err1=s1_dec_err,
                    label1=s1_labels,
                    flux1=s1_flux,
                )
            )
            overlay_source2 = ColumnDataSource(
                data=dict(
                    ra2=s2_ra_deg,
                    dec2=s2_dec_deg,
                    str_ra2=[deg2ra(_s2_radeg) for _s2_radeg in s2_ra_deg],
                    str_dec2=[deg2dec(_s2_decdeg) for _s2_decdeg in s2_dec_deg],
                    ra_err2=s2_ra_err,
                    dec_err2=s2_dec_err,
                    label2=s2_labels,
                    flux2=s2_flux,
                )
            )
            plot_overlay = figure(
                title="Catalogs Overlay",
                x_axis_label="RA ({:s})".format(POSITION_UNIT_SCALER["deg"][1]),
                y_axis_label="DEC ({:s})".format(POSITION_UNIT_SCALER["deg"][1]),
                match_aspect=True,
                tools=("crosshair,pan,wheel_zoom,box_zoom,reset,save"),
            )

            # Add background image if restored_image is provided
            image_range_set = False
            if restored_image:
                try:
                    # Read FITS file
                    with fitsio.open(restored_image) as hdul:
                        img_data = hdul[0].data
                        img_header = hdul[0].header
                        img_wcs = WCS(img_header)

                    # Handle different image dimensions (squeeze to 2D if needed)
                    while img_data.ndim > 2:
                        img_data = img_data[0]

                    # If WCS has more than 2 axes, extract just the spatial axes
                    if img_wcs.naxis > 2:
                        img_wcs = img_wcs.sub((1, 2))  # Keep first two axes (RA, DEC)

                    # Get image shape
                    ny, nx = img_data.shape

                    # Get image bounds in world coordinates using pixel edges.
                    # Use half-pixel offsets so the rendered footprint matches the image exactly.
                    pix_corners = np.array(
                        [[-0.5, -0.5], [nx - 0.5, -0.5], [nx - 0.5, ny - 0.5], [-0.5, ny - 0.5]]
                    )
                    world_corners = img_wcs.all_pix2world(pix_corners, 0)

                    # Extract RA and Dec ranges
                    ra_coords = world_corners[:, 0]
                    dec_coords = world_corners[:, 1]
                    ra_min = np.min(ra_coords)
                    ra_max = np.max(ra_coords)
                    dec_min = np.min(dec_coords)
                    dec_max = np.max(dec_coords)

                    # Ensure data is float and handle NaN/inf values.
                    img_data = np.asarray(img_data, dtype=np.float32)
                    img_data = np.nan_to_num(img_data, nan=0.0, posinf=0.0, neginf=0.0)

                    # Reproject the image onto a regular RA/DEC grid so the background is not
                    # distorted by the sky projection when Bokeh renders it as a flat raster.
                    target_ny, target_nx = img_data.shape
                    target_ra = np.linspace(float(ra_min), float(ra_max), target_nx)
                    target_dec = np.linspace(float(dec_min), float(dec_max), target_ny)
                    ra_grid, dec_grid = np.meshgrid(target_ra, target_dec)
                    try:
                        x_pix, y_pix = img_wcs.world_to_pixel_values(ra_grid, dec_grid)
                        img_display = scipy.ndimage.map_coordinates(
                            img_data,
                            [y_pix, x_pix],
                            order=1,
                            mode="nearest",
                        )
                    except Exception:
                        # Fall back to the original data if reprojection fails for any reason.
                        img_display = img_data

                    # Apply log scaling and normalization for better visibility.
                    # Handle negative values and zeros.
                    img_data_min = np.min(img_display)
                    img_data_positive = img_display - img_data_min + 1e-10
                    img_data_log = np.log10(img_data_positive)

                    # Normalize to 0-1 range.
                    img_vmin, img_vmax = np.nanpercentile(img_data_log, [1, 99])
                    img_normalized = (img_data_log - img_vmin) / (img_vmax - img_vmin + 1e-10)
                    img_normalized = np.clip(img_normalized, 0, 1).astype(np.float32)

                    # Downsample the display raster so the HTML output stays compact.
                    max_display_size = 768
                    if max(img_normalized.shape) > max_display_size:
                        scale = max_display_size / float(max(img_normalized.shape))
                        img_normalized = scipy.ndimage.zoom(
                            img_normalized,
                            zoom=(scale, scale),
                            order=1,
                        ).astype(np.float32)

                    # Use the canvas-native image glyph so the footprint stays clipped to the axes.
                    plot_overlay.image(
                        image=[img_normalized],
                        x=float(ra_min),
                        y=float(dec_min),
                        dw=float(ra_max - ra_min),
                        dh=float(dec_max - dec_min),
                        palette="Greys256",
                        level="image",
                    )
                    # Set plot ranges to match the image footprint exactly.
                    # Keep the astronomical RA direction so source points stay in the correct sky orientation.
                    plot_overlay.x_range = Range1d(float(ra_max), float(ra_min))
                    plot_overlay.y_range = Range1d(float(dec_min), float(dec_max))
                    image_range_set = True
                    LOGGER.info(f"Added background image from {restored_image}")
                except Exception as e:
                    LOGGER.warning(f"Failed to load restored image {restored_image}: {e}")

            if not image_range_set:
                # No background image, still flip RA to increase
                # leftward, using the scatter data's own extent.
                all_overlay_ra = s1_ra_deg + s2_ra_deg
                if all_overlay_ra:
                    ra_lo, ra_hi = min(all_overlay_ra), max(all_overlay_ra)
                    if ra_lo != ra_hi:
                        plot_overlay.x_range = Range1d(float(ra_hi), float(ra_lo))

            plot_overlay.ellipse(
                "ra1",
                "dec1",
                source=overlay_source1,
                width=tolerance / 3600.0,
                height=tolerance / 3600.0,
                line_color=None,
                color="#CAB2D6",
            )
            plot_overlay_1 = plot_overlay.scatter(
                "ra1",
                "dec1",
                name="model1",
                legend_label=model_1_name,
                size=6,
                source=overlay_source1,
                # line_color=None,
                color="blue",
            )
            plot_overlay_2 = plot_overlay.scatter(
                "ra2",
                "dec2",
                name="model2",
                legend_label=model_2_name,
                size=6,
                source=overlay_source2,
                # line_color=None,
                color="red",
            )
            plot_position.title.text_font_size = title_size
            plot_position.xaxis.axis_label_text_font_size = x_label_size
            plot_position.yaxis.axis_label_text_font_size = y_label_size
            plot_position.xaxis.major_label_text_font_size = xmajor_size
            plot_position.yaxis.major_label_text_font_size = ymajor_size
            plot_position.axis.axis_label_text_font_style = "normal"
            plot_overlay.title.text_font_size = title_size
            plot_overlay.xaxis.axis_label_text_font_size = x_label_size
            plot_overlay.yaxis.axis_label_text_font_size = y_label_size
            plot_overlay.legend.label_text_font_size = legend_size
            plot_overlay.xaxis.major_label_text_font_size = xmajor_size
            plot_overlay.yaxis.major_label_text_font_size = ymajor_size
            plot_overlay.axis.axis_label_text_font_style = "normal"
            plot_overlay.title.align = "center"
            plot_overlay.legend.location = "top_left"
            plot_overlay.legend.click_policy = "hide"
            color_bar_height = 100
            # Colorbar Mapper (only when we have valid phase centre distances)
            if has_phase_dist:
                position_mapper = LinearColorMapper(palette="Plasma11", low=min(z), high=max(z))
                color_bar = ColorBar(
                    color_mapper=position_mapper,
                    ticker=plot_position.xaxis.ticker,
                    formatter=plot_position.xaxis.formatter,
                    title=30 * "\t" + "Distance off-axis (deg)",
                    title_text_font_size=bar_size,
                    title_text_align="center",
                    major_label_text_font_size=bar_major_size,
                    orientation="horizontal",
                    location=(0, 0),
                    title_standoff=5,
                )
            else:
                color_bar = None
                position_mapper = None

            #            color_bar_plot = figure(title="Distance off-axis (deg)",
            #                                    title_location="below",
            #                                    height=color_bar_height,
            #                                    toolbar_location=None,
            #                                    outline_line_color=None,
            #                                    min_border=0)
            #            color_bar_plot.title.text_font_size = '10pt'
            # Get errors from the output positions
            err_xs1 = []
            err_ys1 = []
            err_xs2 = []
            err_ys2 = []
            for x, y, xerr, yerr in zip(x_ra, y_dec, np.array(RA_err), np.array(DEC_err)):
                err_xs1.append((x - xerr, x + xerr))
                err_ys1.append((y, y))
                err_xs2.append((x, x))
                err_ys2.append((y - yerr, y + yerr))
            # Create a plot object for errors
            error1_plot = plot_position.multi_line(
                err_xs1, err_ys1, legend_label="Errors", color="red"
            )
            error2_plot = plot_position.multi_line(
                err_xs2, err_ys2, legend_label="Errors", color="red"
            )
            # Disable hover on error bars
            error1_plot.hover_glyph = None
            error2_plot.hover_glyph = None
            # Creat an sigma circle plot object
            sigma_plot = plot_position.line(np.array(x1), np.array(y1), legend_label="Sigma")
            # Create position data points plot object
            scatter_renderer = plot_position.scatter(
                "ra_offset",
                "dec_offset",
                name="data",
                source=source,
                size=7,
                line_color=None,
                legend_label="Data",
                fill_color=(
                    {"field": "phase_centre_dist", "transform": position_mapper}
                    if position_mapper is not None
                    else "navy"
                ),
            )
            # Table with stats data
            deci = DECIMALS  # round off to this decimal places
            cols = ["Stats", "Value"]
            stats = {
                "Stats": [
                    "Total sources",
                    "(RA, DEC) mean offset ['']",
                    "Sigma sources",
                    "(RA, DEC) sigma offset ['']",
                ],
                "Value": [
                    recovered_sources,
                    # already in arcsec, do not convert again
                    f"({round(RA_mean, deci)},{round(DEC_mean, deci)})",
                    one_sigma_sources,
                    f"({round(r1, deci)},{round(r2, deci)})",
                ],
            }
            source = ColumnDataSource(data=stats)
            columns = [TableColumn(field=x, title=x.capitalize()) for x in cols]
            dtab = DataTable(
                source=source, columns=columns, width=450, max_width=500, height=100, max_height=150
            )
            table_title = Div(text="Cross Matching Statistics")
            table_title.align = "center"
            stats_table = column([table_title, dtab])
            # Attaching the hover object with labels - only to scatter points, not error bars
            hover = plot_position.select(dict(type=HoverTool))
            hover.renderers = [scatter_renderer]
            hover.tooltips = OrderedDict(
                [
                    ("source", "(@label)"),
                    ("(S1,S2) [mJy]", "(@flux_s1, @flux_s2)"),
                    ("(RA,DEC)", "(@ra_dec)"),
                    ("(RA_err,DEC_err)", "(@ra_err, @dec_err)"),
                    ("(RA_offset,DEC_offset)", "(@ra_offset, @dec_offset)"),
                    ("Distance off-axis", "@phase_centre_dist"),
                ]
            )
            plot_overlay.add_tools(
                HoverTool(
                    renderers=[plot_overlay_1],
                    tooltips=OrderedDict(
                        [
                            ("source1", "@label1"),
                            ("Flux (mJy)", "@flux1"),
                            ("(RA,DEC)", "(@str_ra1, @str_dec1)"),
                            ("(RA_err,DEC_err)", "(@ra_err1, @dec_err1)"),
                        ]
                    ),
                )
            )
            plot_overlay.add_tools(
                HoverTool(
                    renderers=[plot_overlay_2],
                    tooltips=OrderedDict(
                        [
                            ("source2", "@label2"),
                            ("Flux (mJy)", "@flux2"),
                            ("(RA,DEC)", "(@str_ra2, @str_dec2)"),
                            ("(RA_err,DEC_err)", "(@ra_err2, @dec_err2)"),
                        ]
                    ),
                )
            )
            # Legend position and title align
            plot_position.legend.location = "top_left"
            plot_position.legend.click_policy = "hide"
            plot_position.title.align = "center"
            # Colorbar position (only when we have a colour bar to place)
            if color_bar is not None:
                plot_position.add_layout(color_bar, "below")
            plot_position.legend.label_text_font_size = legend_size
            #          color_bar_plot.add_layout(color_bar, "below")
            #          color_bar_plot.title.align = "center"
            if svg:
                plot_overlay.output_backend = "svg"
                plot_position.output_backend = "svg"
                svg_prefix = ".".join(outfile.split(".")[:-1])
                export_svgs(column(plot_overlay), filename=f"{svg_prefix}_1.svg")
                export_svgs(column(plot_position), filename=f"{svg_prefix}_2.svg")
            # Append object to plot list
            position_plot_list.append(column(row(plot_position, plot_overlay, column(stats_table))))

        else:
            LOGGER.warn("No plot astrometric created for {}".format(model_pair[1]["path"]))
    if position_plot_list:
        # Make the plots in a column layout
        position_plots = column(position_plot_list)
        if return_layout:
            return position_plots
        # Save the plot (html)
        save(position_plots, title=outfile)
        LOGGER.info("Saving astrometry comparisons in {}".format(outfile))
    return None


def _residual_plotter(
    res_noise_images,
    points=None,
    results=None,
    inline=False,
    prefix=None,
    title_size="16pt",
    x_label_size="12pt",
    y_label_size="12pt",
    legend_size="10pt",
    xmajor_size="12pt",
    ymajor_size="12pt",
    units="micro",
    svg=False,
    sort_by="distance",
    return_layout=False,
):
    """Plot ratios of random residuals and noise

    Parameters
    ----------
    res_noise_images: dict
        Structured input images with labels.
    points: int
        Number of data point to generate in case of random residuals
    results: dict
        Structured output results.
    inline : bool
        Allow inline plotting inside a notebook.
    prefix : str
        Prefix for output htmls

    """
    if points:
        title = "Random Residual Noise"
        if prefix:
            outfile = f"{prefix}-RandomResidualNoiseRatio.html"
        else:
            outfile = "RandomResidualNoiseRatio.html"
    else:
        title = "Source Residual Noise"
        if prefix:
            outfile = f"{prefix}-SourceResidualNoiseRatio.html"
        else:
            outfile = "SourceResidualNoiseRatio.html"
    output_file(outfile)
    residual_plot_list = []
    for residual_pair in res_noise_images:
        residuals1 = []
        residuals2 = []
        name_labels = []
        phase_centre_dist = []
        res_noise_ratio = []
        res_image = residual_pair[0]["label"]
        res1_mins = []
        res2_mins = []
        model_fluxes = []
        for res_src in _sort_source_rows(results[res_image], sort_by):
            residuals1.append(res_src[0])
            residuals2.append(res_src[1])
            res_noise_ratio.append(res_src[2])
            phase_centre_dist.append(res_src[3])
            name_labels.append(res_src[4])
            # only the skymodel path carries flux and the signed statistics
            if len(res_src) >= len(SOURCE_RESIDUAL_FIELDS):
                model_fluxes.append(res_src[5])
                res1_mins.append(res_src[6])
                res2_mins.append(res_src[7])
        if len(name_labels) > 1:
            # Get sigma value of residuals
            res1 = np.array(residuals1) * FLUX_UNIT_SCALER[units][0]
            res2 = np.array(residuals2) * FLUX_UNIT_SCALER[units][0]
            # Get ratio data
            y1 = np.array(res_noise_ratio)
            # Plot the quantity the rows were ordered by, not its rank: with rank on
            # the x axis neighbouring points can be 0.001 deg or 0.5 deg apart, so the
            # spacing carries no information and a turnover cannot be located.
            x1 = np.array(_sort_axis_values(sort_by, phase_centre_dist, model_fluxes))
            # Create additional feature on the plot such as hover, display text
            TOOLS = "crosshair,pan,wheel_zoom,box_zoom,reset,hover,save"
            hover_data = dict(
                x=x1, y=y1, res1=res1, res2=res2, label=name_labels,
                dist=list(phase_centre_dist),
            )
            if len(model_fluxes) == len(name_labels):
                hover_data["flux"] = list(model_fluxes)
            source = ColumnDataSource(data=hover_data)
            text1 = residual_pair[0]["path"].split("/")[-1].split(".fits")[0]
            text2 = residual_pair[1]["path"].split("/")[-1].split(".fits")[0]
            # Get y2 label and range
            y2_label = "Flux density ({})".format(FLUX_UNIT_SCALER[units][1])
            # Residuals span several decades, and the figure's y scale is
            # logarithmic - an extra range inherits that scale, so a linear range
            # starting at or below zero maps to nothing and its ticks disappear.
            both = np.concatenate([np.asarray(res1, dtype=float), np.asarray(res2, dtype=float)])
            both = both[both > 0]
            y_max = float(both.max()) if both.size else 1.0
            y_min = float(both.min()) if both.size else 1e-6
            # Create a plot objects and set axis limits
            plot_residual = figure(
                # Log scale for the ratio: on a linear axis "twice as bad" (2.0) sits
                # twice as far from 1.0 as "twice as good" (0.5), so equal-sized
                # changes look unequal. Ratios of standard deviations are positive,
                # so a log axis is always defined here.
                y_axis_type="log",
                title=title,
                x_axis_label=(
                    _SORT_AXIS_LABEL.get(sort_by, "Sources")
                    if (sort_by == "distance" or (sort_by == "flux" and model_fluxes))
                    else "Sources"
                ),
                y_axis_label="Res1-to-Res2",
                width=1200,
                height=800,
                tools=TOOLS,
            )
            positive = y1[y1 > 0]
            plot_residual.y_range = Range1d(
                start=(positive.min() * 0.9 if positive.size else 0.1),
                end=(positive.max() * 1.1 if positive.size else 10.0),
            )
            # mark no-change, the reference the eye needs on a ratio axis
            plot_residual.add_layout(
                Span(location=1.0, dimension="width", line_color="grey",
                     line_dash="dashed", line_width=1)
            )
            plot_residual.extra_y_ranges = {y2_label: Range1d(start=y_min * 0.9, end=y_max * 1.1)}
            plot_residual.extra_y_scales = {y2_label: LogScale()}
            plot_residual.add_layout(
                LogAxis(y_range_name=y2_label, axis_label=y2_label), "right"
            )
            plot_residual.axis.axis_label_text_font_style = "bold"
            # Scatter, not line: these are independent measurements at scattered sky
            # positions, so a line between neighbouring sources implies a continuity
            # that does not exist - it only reflects the chosen ordering. The other
            # plots already reserve line() for reference lines.
            res1_object = plot_residual.scatter(
                "x",
                "res1",
                source=source,
                size=4,
                alpha=0.5,
                marker="circle",
                color="red",
                legend_label=f"res1: {text1}",
                y_range_name=y2_label,
            )
            res2_object = plot_residual.scatter(
                "x",
                "res2",
                source=source,
                size=4,
                alpha=0.5,
                marker="square",
                color="blue",
                legend_label=f"res2: {text2}",
                y_range_name=y2_label,
            )
            res_ratio_object = plot_residual.scatter(
                "x",
                "y",
                name="ratios",
                source=source,
                size=4,
                alpha=0.5,
                marker="triangle",
                color="green",
                legend_label="res1-to-res2",
            )
            plot_residual.title.text_font_size = title_size
            plot_residual.xaxis.axis_label_text_font_size = x_label_size
            plot_residual.yaxis.axis_label_text_font_size = y_label_size
            plot_residual.legend.label_text_font_size = legend_size
            plot_residual.legend.click_policy = "hide"
            plot_residual.xaxis.major_label_text_font_size = xmajor_size
            plot_residual.yaxis.major_label_text_font_size = ymajor_size
            # Table with stats data
            cols = ["Stats", "Value"]
            stats = _residual_table_stats(
                text1,
                text2,
                residuals1,
                residuals2,
                res1_mins,
                res2_mins,
                model_fluxes,
                units,
            )
            tail_names, tail_values = _ratio_tail_counts(residuals1, residuals2)
            stats["Stats"] += tail_names
            stats["Value"] += tail_values
            source = ColumnDataSource(data=_format_table_stats(stats))
            columns = [TableColumn(field=x, title=x.capitalize()) for x in cols]
            dtab = DataTable(
                source=source, columns=columns, width=550, max_width=800, height=300, max_height=400
            )
            table_title = Div(text="Cross Match Stats")
            table_title.align = "center"
            stats_table = column([table_title, dtab])
            # Attaching the hover object with labels
            hover = plot_residual.select(dict(type=HoverTool))
            hover.tooltips = OrderedDict(
                [
                    ("source", "@label"),
                    ("ratio", "@y"),
                    ("(Res1,Res2)", "(@res1,@res2)"),
                    ("distance (deg)", "@dist"),
                ]
            )
            # Position of legend and title align
            plot_residual.legend.location = "top_left"
            plot_residual.title.align = "center"
            # Add object to plot list
            residual_plot_list.append(row(plot_residual, column(stats_table)))
            if svg:
                plot_residual.output_backend = "svg"
                prefix = ".".join(outfile.split(".")[:-1])
                try:
                    export_svgs(plot_residual, filename=f"{prefix}.svg")
                except (RuntimeError, ImportError) as err:
                    # bokeh's exporter drives a real browser (selenium plus firefox or
                    # chromium). Without one, skip this SVG rather than abort the run -
                    # the cutout SVGs are drawn with matplotlib and need no browser.
                    LOGGER.warning(f"Skipping SVG of the noise-ratio plot: {err}")
        else:
            LOGGER.warn("No plot created. Found 0 or 1 data point in {}".format(res_image))

    if residual_plot_list:
        # Make the plots in a column layout
        residual_plots = column(residual_plot_list)
        if return_layout:
            # the caller combines this into a tabbed report instead
            return residual_plots
        # Save the plot (html)
        save(residual_plots, title=outfile)
        LOGGER.info("Saving residual comparision plots {}".format(outfile))
    return None


def _random_residual_results(res_noise_images, data_points=None, fov_factor=None, area_factor=None):
    """Plot ratios of random residuals and noise

    Parameters
    ----------
    res_noise_images: list
        List of dictionaries with residual images
    data_points: int
        Number of data points to extract
    area_factor : float
        Factor to multiply the beam area
    fov_factor : float
        Factor to multiply the field of view for random points

    Returns
    -------
    results : dict
        Dictionary of source residual properties from each residual image.

    """
    LOGGER.info("Plotting ratios of random residuals and noise")
    # dictinary to store results
    results = dict()
    # Get beam size otherwise use default (~6``).
    beam_default = (0.00151582804885738, 0.00128031965017612, 20.0197348935424)
    for images in res_noise_images:
        # Source counter
        i = 0
        # Get label
        res_label1 = images[0]["label"]
        # Get residual image names
        res_image1 = images[0]["path"]
        res_image2 = images[1]["path"]
        # Data structure for residuals compared
        results[res_label1] = []
        # Get fits info
        fits_info = fitsInfo(res_image1)
        # Get beam size otherwise use default (~6``).
        beam_deg = fits_info["b_size"] if fits_info["b_size"] else beam_default
        # In case the images was not deconvloved aslo use default beam
        if beam_deg == (0.0, 0.0, 0.0):
            beam_deg = beam_default
        # Open residual images header
        res_hdu1 = fitsio.open(res_image1)
        res_hdu2 = fitsio.open(res_image2)
        # Get data from residual images
        res_data1 = res_hdu1[0].data
        res_data2 = res_hdu2[0].data
        # Plain 2D images (no freq/Stokes axes) are common ,
        # pad up to the (1, 1, y, x) shape the indexing
        # to always supply a 4D cube.
        while res_data1.ndim < 4:
            res_data1 = res_data1[np.newaxis]
        while res_data2.ndim < 4:
            res_data2 = res_data2[np.newaxis]
        # Get random pixel coordinates (fits_info["centre"] is already
        # genuine ICRS, fitsInfo() converts from the image's native WCS
        # frame, e.g. Galactic, once at the source)
        pix_coord_deg = _get_random_pixel_coord(
            data_points,
            phase_centre=fits_info["centre"],
            sky_area=fits_info["skyArea"] * fov_factor,
        )
        # Get the number of frequency channels
        nchan1 = res_data1.shape[1] if res_data1.shape[0] == 1 else res_data1.shape[0]
        nchan2 = res_data2.shape[1] if res_data2.shape[0] == 1 else res_data2.shape[0]
        for RA, DEC in pix_coord_deg:
            i += 1
            # Get width of box around source
            width = int(deg2arcsec(beam_deg[0]) * area_factor)
            # Get a image slice around source
            imslice = get_box(fits_info["wcs"], (RA, DEC), width)
            # Get noise rms in the box around the point coordinate
            res1_area = res_data1[0, 0, :, :][imslice]
            res2_area = res_data2[0, 0, :, :][imslice]
            # Ignore empty arrays due to points at the edge
            if not res1_area.size or not res2_area.size:
                continue
            res1_rms = res1_area.std()
            res2_rms = res2_area.std()
            # if image is cube then average along freq axis
            if nchan1 > 1:
                flux_rms1 = 0.0
                for frq_ax in range(nchan1):
                    # In case the first two axes are swapped
                    if res_data1.shape[0] == 1:
                        target_area1 = res_data1[0, frq_ax, :, :][imslice]
                    else:
                        target_area1 = res_data1[frq_ax, 0, :, :][imslice]
                    # Sum of all the fluxes
                    flux_rms1 += target_area1.std()
                # Get the average std and mean along all frequency channels
                res1_rms = flux_rms1 / float(nchan1)
            if nchan2 > 1:
                flux_rms2 = 0.0
                for frq_ax in range(nchan2):
                    # In case the first two axes are swapped
                    if res_data2.shape[0] == 1:
                        target_area2 = res_data2[0, frq_ax, :, :][imslice]
                    else:
                        target_area2 = res_data2[frq_ax, 0, :, :][imslice]
                    # Sum of all the fluxes
                    flux_rms2 += target_area2.std()
                # Get the average std and mean along all frequency channels
                res2_rms = flux_rms2 / float(nchan2)
            # Get phase centre and determine phase centre distance
            RA0 = fits_info["centre"][0]
            DEC0 = fits_info["centre"][1]
            phase_centre_dist = np.sqrt((RA - RA0) ** 2 + (DEC - DEC0) ** 2)
            # Store all outputs in the results data structure
            results[res_label1].append(
                [
                    res1_rms * 1e0,
                    res2_rms * 1e0,
                    res1_rms / res2_rms * 1e0,
                    phase_centre_dist,
                    "source{0}".format(i),
                ]
            )
    return results


#: Column names for the per-source rows returned by _source_residual_results.
#: The rows are positional lists and several plotters index them by number, so new
#: statistics are appended at the end and existing positions never move.
SOURCE_RESIDUAL_FIELDS = [
    "res1_rms",
    "res2_rms",
    "rms_ratio",
    "phase_centre_dist",
    "name",
    "model_flux",
    "res1_min",
    "res2_min",
    "res1_sum_neg",
    "res2_sum_neg",
    "ra_deg",
    "dec_deg",
]


#: x-axis label for each ordering, so the plot says what it is sorted by.
_SORT_AXIS_LABEL = {
    "flux": "Model flux (Jy)",
    "distance": "Distance from phase centre (deg)",
    "none": "Sources",
}


def _sort_axis_values(sort_by, phase_centre_dist, model_flux):
    """x values matching the chosen ordering.

    Falls back to the source index when the rows cannot support the request - the
    random-positions path has no flux column - so the axis label and the values
    always agree.
    """
    if sort_by == "distance" and len(phase_centre_dist):
        return list(phase_centre_dist)
    if sort_by == "flux" and len(model_flux):
        return list(model_flux)
    return list(range(len(phase_centre_dist)))

#: How the per-source rows may be ordered along the plot's x axis.
SOURCE_SORT_CHOICES = ("flux", "distance", "none")


def _sort_source_rows(rows, sort_by="distance"):
    """Order per-source rows for plotting.

    Unsorted, the x axis is catalogue order, which is arbitrary - so a real trend
    with brightness or off-axis distance is scattered across the plot and reads as
    noise. Both quantities are already stored per row.

    _random_residual_results rows stop at the name and carry no flux, so anything
    they cannot support falls back to the original order.
    """
    if sort_by in (None, "none") or not rows:
        return list(rows)
    field = "model_flux" if sort_by == "flux" else "phase_centre_dist"
    index = SOURCE_RESIDUAL_FIELDS.index(field)
    if len(rows[0]) <= index:
        return list(rows)
    # brightest first, but nearest first - the interesting end in each case
    return sorted(rows, key=lambda row: row[index], reverse=(sort_by == "flux"))


def _residual_table_stats(
    label1, label2, res1_std, res2_std, res1_min, res2_min, model_flux, units,
    hole_fraction=0.1,
):
    """Build the rows of the plot's "Cross Match Stats" table.

    Res1-to-Res2 is mean(res1)/mean(res2), which matches both the per-source
    rms_ratio column and the green line on the plot. It previously computed
    mean(res2)/mean(res1) under that same label, so the table reported the
    inverse of what the plot drew.
    """
    scale, unit = FLUX_UNIT_SCALER[units][0], FLUX_UNIT_SCALER[units][1]
    names = [f"{label1} ({unit})", f"{label2} ({unit})", "Res1-to-Res2"]
    values = [
        float(np.mean(res1_std)) * scale,
        float(np.mean(res2_std)) * scale,
        float(np.mean(res1_std) / np.mean(res2_std)),
    ]
    if not (len(res1_min) and len(res2_min)):
        return {"Stats": names, "Value": values}
    # std is sign-blind, so report the signed statistics alongside it
    names += [f"Mean deepest negative res1 ({unit})", f"Mean deepest negative res2 ({unit})"]
    values += [float(np.mean(res1_min)) * scale, float(np.mean(res2_min)) * scale]
    if len(model_flux):
        flux = np.asarray(model_flux, dtype=float)
        pct = int(hole_fraction * 100)
        for tag, mins in (("res1", res1_min), ("res2", res2_min)):
            deep = int(np.sum(np.asarray(mins, dtype=float) < -hole_fraction * flux))
            names.append(f"Sources with {tag} hole > {pct}% of flux (of {flux.size})")
            values.append(float(deep))
    return {"Stats": names, "Value": values}


def _ratio_tail_counts(res1_std, res2_std, thresholds=(5.0, 10.0)):
    """How many sources sit far from no-change, in each direction.

    The mean ratio hides this: a handful of badly damaged sources moves it very
    little, so a count of the tail is what distinguishes "a bit noisier overall"
    from "some sources were wrecked". Reported both ways round, since a threshold
    of 5 and one of 1/5 are the same distance from 1.0 on the log axis.
    """
    ratio = np.asarray(res1_std, dtype=float) / np.asarray(res2_std, dtype=float)
    ratio = ratio[np.isfinite(ratio)]
    names, values = [], []
    for limit in thresholds:
        names.append(f"Sources with ratio > {limit:g} (res2 better, of {ratio.size})")
        values.append(float(np.sum(ratio > limit)))
        names.append(f"Sources with ratio < 1/{limit:g} (res1 better, of {ratio.size})")
        values.append(float(np.sum(ratio < 1.0 / limit)))
    return names, values


def _format_table_stats(stats):
    """Render the stats table values for display.

    Raw floats show as 0.00018758542137220502; fluxes want scientific notation,
    ratios a few decimals, and counts no decimals at all.
    """
    out = []
    for value in stats["Value"]:
        if not isinstance(value, float):
            out.append(str(value))
        elif value == 0:
            out.append("0")
        elif abs(value) < 0.01:
            out.append(f"{value:.3e}")
        elif float(value).is_integer():
            out.append(f"{int(value)}")
        else:
            out.append(f"{value:.4f}")
    return {"Stats": list(stats["Stats"]), "Value": out}


#: Cutout grid shape. Fixed on purpose: 18 is enough to show a pattern, more stamps
#: make the page heavier without showing more, and a settable grid invites separate
#: row and column knobs.
CUTOUT_COUNT = 18
CUTOUT_COLUMNS = 3
#: Half-width of each stamp in pixels (64x64 stamps). Stamps are never downsampled:
#: a negative bowl is only a few beams across, so downsampling would erase it.
CUTOUT_HALF_WIDTH = 32
#: The side-by-side map marks negatives below this many times the noise.
MAP_NOISE_FACTOR = 5.0
#: Target size of the downsampled side-by-side map, in pixels per side.
MAP_DISPLAY_PIXELS = 800


def _image_plane(path):
    """First Stokes/channel plane of a FITS image as float32, and its celestial WCS.

    Cubes contribute their first channel, matching the box statistics in
    _source_residual_results.
    """
    with fitsio.open(path) as hdul:
        data = np.array(hdul[0].data, dtype=np.float32)
        wcs = WCS(hdul[0].header).celestial
    while data.ndim < 4:
        data = data[np.newaxis]
    return data[0, 0], wcs


def _same_pixel_grid(shape1, wcs1, shape2, wcs2):
    """True when two images share size, projection, reference pixel and pixel scale.

    Everything on the cutouts page compares the two images pixel for pixel, which
    only means something on a common grid.
    """
    return (
        tuple(shape1) == tuple(shape2)
        and list(wcs1.wcs.ctype) == list(wcs2.wcs.ctype)
        and np.allclose(wcs1.wcs.crpix, wcs2.wcs.crpix)
        and np.allclose(wcs1.wcs.crval, wcs2.wcs.crval)
        and np.allclose(wcs1.pixel_scale_matrix, wcs2.pixel_scale_matrix)
    )


def _robust_noise(plane):
    """MAD-based noise estimate, from every 4th pixel for speed."""
    sample = plane[::4, ::4]
    sample = sample[np.isfinite(sample)]
    if not sample.size:
        return 0.0
    return float(1.4826 * np.median(np.abs(sample - np.median(sample))))


def _map_threshold(plane1, plane2, factor=MAP_NOISE_FACTOR):
    """One negative threshold for both panels of the side-by-side map.

    Set by the noisier image, so the cleaner image cannot choose a threshold that
    flatters it, and the same for both so their counts are comparable.
    """
    return -factor * max(_robust_noise(plane1), _robust_noise(plane2))


def _block_reduce(plane, factor, reducer):
    """Downsample by an integer factor, dropping any ragged edge."""
    ny = (plane.shape[0] // factor) * factor
    nx = (plane.shape[1] // factor) * factor
    view = plane[:ny, :nx].reshape(ny // factor, factor, nx // factor, factor)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-blank blocks
        return reducer(view, axis=(1, 3))


def _worse_marks(plane1, plane2, threshold, factor):
    """Blocks to mark on each panel: below threshold there AND deeper than the other image.

    Marking every block below threshold puts the same clumps on both panels, because
    negatives cluster around the same bright sources in both, so the panels look alike
    whichever image is worse. Block minima rather than means, so downsampling cannot
    erase a hole. Blanked blocks compare False and are never marked.
    """
    min1 = _block_reduce(plane1, factor, np.nanmin)
    min2 = _block_reduce(plane2, factor, np.nanmin)
    with np.errstate(invalid="ignore"):
        return (min1 < threshold) & (min1 < min2), (min2 < threshold) & (min2 < min1)


def _overlaps(x, y, spots, half):
    """Whether a stamp at (x, y) would overlap one already chosen."""
    return any(abs(x - s["x"]) < 2 * half and abs(y - s["y"]) < 2 * half for s in spots)


def _which_worse(v1, v2):
    return "2" if v2 < v1 else ("1" if v1 < v2 else "neither")


def _pick_source_spots(rows, shape, wcs, count=CUTOUT_COUNT, half=CUTOUT_HALF_WIDTH):
    """The sources whose deepest negative changed most between the images.

    Ranked by the size of the change in either direction, so swapping the two images
    picks the same sources and only flips which one is reported worse. Sources whose
    stamps would overlap one already chosen are skipped, so a close pair does not show
    the same bowl twice.
    """
    col = {f: SOURCE_RESIDUAL_FIELDS.index(f) for f in
           ("name", "res1_min", "res2_min", "ra_deg", "dec_deg")}
    ranked = sorted(rows, key=lambda r: -abs(r[col["res2_min"]] - r[col["res1_min"]]))
    ny, nx = shape
    spots = []
    for r in ranked:
        x, y = wcs.wcs_world2pix(r[col["ra_deg"]], r[col["dec_deg"]], 0)
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        x, y = int(round(float(x))), int(round(float(y)))
        if not (0 <= x < nx and 0 <= y < ny) or _overlaps(x, y, spots, half):
            continue
        v1, v2 = float(r[col["res1_min"]]), float(r[col["res2_min"]])
        name = str(r[col["name"]])
        worse = _which_worse(v1, v2)
        spots.append(dict(
            x=x, y=y, tag=name, name=name, v1=v1, v2=v2, worse=worse,
            title=f"{name}   {v1 * 1e3:.2f} \u2192 {v2 * 1e3:.2f} mJy   (worse in {worse})",
        ))
        if len(spots) == count:
            break
    return spots


def _pick_pixel_changes(plane1, plane2, wcs, count=CUTOUT_COUNT, half=CUTOUT_HALF_WIDTH):
    """The biggest pixel changes (image 2 minus image 1) anywhere, in either direction.

    Needs no catalogue. This answers "where did the sky change most" - sources removed
    or changed in brightness - rather than "where did new negative artefacts appear",
    since a few mJy of flux change outranks a sub-mJy ripple.
    """
    diff = plane2 - plane1
    work = np.abs(diff)
    work[~np.isfinite(work)] = 0.0
    spots = []
    for k in range(count):
        flat = int(np.argmax(work))
        if work.flat[flat] <= 0.0:
            break
        y, x = (int(v) for v in np.unravel_index(flat, work.shape))
        change = float(diff[y, x])
        ra, dec = (float(v) for v in wcs.wcs_pix2world(x, y, 0))
        where = SkyCoord(ra, dec, unit="deg").to_string("hmsdms", sep=":", precision=0)
        lower = "2" if change < 0 else "1"
        spots.append(dict(
            x=x, y=y, tag=str(k + 1), name=where,
            v1=float(plane1[y, x]), v2=float(plane2[y, x]), worse=lower,
            title=f"#{k + 1}  {where}   {lower} lower by {abs(change) * 1e3:.2f} mJy",
        ))
        work[max(0, y - 2 * half):y + 2 * half, max(0, x - 2 * half):x + 2 * half] = 0.0
    return spots


def _stamp(plane, x, y, half=CUTOUT_HALF_WIDTH):
    """Square stamp centred on (x, y), padded with NaN where it runs off the image."""
    out = np.full((2 * half, 2 * half), np.nan, dtype=np.float32)
    y0, x0 = y - half, x - half
    sy0, sx0 = max(0, y0), max(0, x0)
    sy1, sx1 = min(plane.shape[0], y + half), min(plane.shape[1], x + half)
    if sy1 > sy0 and sx1 > sx0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = plane[sy0:sy1, sx0:sx1]
    return out


def _stamp_limit(a, b, floor):
    """Symmetric colour limit for a stamp pair, set by the deeper negative of the two.

    Shared by both stamps so they are directly comparable. Set from the negatives, so
    holes stay vivid and bright positives saturate; never below the floor, so a clean
    pair is not stretched until its noise looks like structure.
    """
    finite = np.concatenate([a[np.isfinite(a)], b[np.isfinite(b)]])
    deepest = float(finite.min()) if finite.size else 0.0
    return max(abs(min(deepest, 0.0)) * 1.5, floor)


def _stamp_pair_layout(plane1, plane2, spot, floor, size=150, half=CUTOUT_HALF_WIDTH):
    """Two touching stamps (image 1, image 2) with a shared scale and linked zoom."""
    a = _stamp(plane1, spot["x"], spot["y"], half) * 1e3
    b = _stamp(plane2, spot["x"], spot["y"], half) * 1e3
    limit = _stamp_limit(a, b, floor * 1e3)
    # RdBu11 runs dark blue -> dark red, so negatives are blue and positives red
    mapper = LinearColorMapper(palette=RdBu11, low=-limit, high=limit)
    stamps = []
    for data, number in ((a, "1"), (b, "2")):
        fig = figure(width=size, height=size, x_range=(0, 2 * half), y_range=(0, 2 * half),
                     tools="pan,wheel_zoom,reset", toolbar_location=None, min_border=0)
        fig.image(image=[data], x=0, y=0, dw=2 * half, dh=2 * half, color_mapper=mapper)
        fig.text([2], [2], text=[number], text_font_size="10pt", text_font_style="bold")
        fig.axis.visible = False
        fig.grid.visible = False
        stamps.append(fig)
    # zoom or pan one stamp and its partner follows
    stamps[1].x_range = stamps[0].x_range
    stamps[1].y_range = stamps[0].y_range
    return column(Div(text=f"<b>{spot['title']}</b>", styles={"font-size": "11px"}),
                  row(*stamps, spacing=0))


def _cutouts_layout(plane1, plane2, spots, label1, label2, reference=None):
    """Side-by-side map, optional reference pair, then the grid of stamp pairs."""
    threshold = _map_threshold(plane1, plane2)
    noise = -threshold / MAP_NOISE_FACTOR
    factor = max(1, int(np.ceil(max(plane1.shape) / MAP_DISPLAY_PIXELS)))
    worse1, worse2 = _worse_marks(plane1, plane2, threshold, factor)
    ny, nx = plane1.shape
    grey = LinearColorMapper(palette=Greys256, low=-max(MAP_NOISE_FACTOR * noise, 1e-12),
                             high=max(MAP_NOISE_FACTOR * noise, 1e-12))
    spot_source = ColumnDataSource(dict(
        x=[sp["x"] for sp in spots], y=[sp["y"] for sp in spots],
        tag=[sp["tag"] for sp in spots], name=[sp["name"] for sp in spots],
        v1=[f"{sp['v1'] * 1e3:.3f}" for sp in spots], v2=[f"{sp['v2'] * 1e3:.3f}" for sp in spots],
        worse=[sp["worse"] for sp in spots],
    ))
    panels = []
    for plane, worse, label in ((plane1, worse1, label1), (plane2, worse2, label2)):
        with np.errstate(invalid="ignore"):
            count = int(np.sum(plane < threshold))
        panel = figure(
            title=f"{label}: {count:,} px below {threshold * 1e3:.3f} mJy "
                  "(red = deeper here than in the other image)",
            width=560, height=560, x_range=(0, nx), y_range=(0, ny), match_aspect=True,
            tools="pan,wheel_zoom,box_zoom,reset",
        )
        display = _block_reduce(plane, factor, np.nanmean)
        panel.image(image=[display], x=0, y=0, dw=display.shape[1] * factor,
                    dh=display.shape[0] * factor, color_mapper=grey)
        yy, xx = np.nonzero(worse)
        panel.scatter(xx * factor + factor / 2, yy * factor + factor / 2,
                      size=2, color="red", alpha=0.6)
        circles = panel.scatter("x", "y", source=spot_source, size=14, fill_alpha=0,
                                line_color="cyan", line_width=2)
        panel.text("x", "y", text="tag", source=spot_source, x_offset=9, y_offset=-4,
                   text_color="cyan", text_font_size="9pt")
        panel.add_tools(HoverTool(renderers=[circles], tooltips=[
            ("where", "@name"), ("1 / 2 (mJy)", "@v1 / @v2"), ("worse in", "@worse")]))
        if reference is not None:
            panel.scatter([reference["x"]], [reference["y"]], marker="star", size=18,
                          fill_alpha=0, line_color="yellow", line_width=2)
        panel.axis.visible = False
        panels.append(panel)
    panels[1].x_range = panels[0].x_range
    panels[1].y_range = panels[0].y_range

    parts = [Div(text="<h3>Side-by-side</h3>"), row(*panels)]
    if reference is not None:
        parts += [Div(text="<h3>Reference position</h3>"),
                  _stamp_pair_layout(plane1, plane2, reference, noise * MAP_NOISE_FACTOR)]
    parts.append(Div(text=f"<h3>{len(spots)} biggest changes</h3>"))
    cells = [_stamp_pair_layout(plane1, plane2, sp, noise * MAP_NOISE_FACTOR) for sp in spots]
    for i in range(0, len(cells), CUTOUT_COLUMNS):
        parts.append(row(*cells[i:i + CUTOUT_COLUMNS], spacing=25))
    return column(*parts)


def _save_map_svg(plane1, plane2, spots, label1, label2, outname, reference=None):
    """The side-by-side map as a publication SVG, via matplotlib (optional dependency).

    Same content as the HTML panels: downsampled images, red where that image is worse,
    the chosen spots circled and labelled, and each image's count in its title.
    """
    try:
        from matplotlib.figure import Figure
    except ImportError:
        LOGGER.warning("SVGs are requested but matplotlib is not installed")
        return None
    threshold = _map_threshold(plane1, plane2)
    noise = -threshold / MAP_NOISE_FACTOR
    factor = max(1, int(np.ceil(max(plane1.shape) / MAP_DISPLAY_PIXELS)))
    worse1, worse2 = _worse_marks(plane1, plane2, threshold, factor)
    limit = max(MAP_NOISE_FACTOR * noise, 1e-12)
    fig = Figure(figsize=(12, 6.4))
    for k, (plane, worse, label) in enumerate(((plane1, worse1, label1), (plane2, worse2, label2))):
        ax = fig.add_subplot(1, 2, k + 1)
        display = _block_reduce(plane, factor, np.nanmean)
        extent = (0, display.shape[1] * factor, 0, display.shape[0] * factor)
        ax.imshow(display, origin="lower", cmap="gray", vmin=-limit, vmax=limit, extent=extent)
        yy, xx = np.nonzero(worse)
        ax.scatter(xx * factor + factor / 2, yy * factor + factor / 2, s=1, c="red", alpha=0.6,
                   linewidths=0)
        for spot in spots:
            ax.scatter([spot["x"]], [spot["y"]], s=90, facecolors="none", edgecolors="cyan",
                       linewidths=1.2)
            ax.annotate(spot["tag"], (spot["x"], spot["y"]), xytext=(5, -3),
                        textcoords="offset points", color="cyan", fontsize=6)
        if reference is not None:
            ax.scatter([reference["x"]], [reference["y"]], marker="*", s=160,
                       facecolors="none", edgecolors="yellow", linewidths=1.2)
        with np.errstate(invalid="ignore"):
            count = int(np.sum(plane < threshold))
        ax.set_title(f"{label}\n{count:,} px below {threshold * 1e3:.3f} mJy "
                     "(red = deeper here than in the other)", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(outname)
    return outname


def _save_cutouts_svg(plane1, plane2, spots, floor, outname, reference=None,
                      half=CUTOUT_HALF_WIDTH):
    """The stamp grid as one publication SVG, via matplotlib (optional dependency).

    matplotlib keeps text and labels as vectors and embeds each small stamp as a
    compact raster, so an SVG of 64x64 stamps stays light.
    """
    try:
        from matplotlib.colors import TwoSlopeNorm
        from matplotlib.figure import Figure
    except ImportError:
        LOGGER.warning("SVGs are requested but matplotlib is not installed")
        return None
    # The reference gets a row of its own above the grid, so the grid keeps its shape.
    offset = 1 if reference is not None else 0
    cells = [(0, 0, reference)] if reference is not None else []
    cells += [(offset + k // CUTOUT_COLUMNS, k % CUTOUT_COLUMNS, spot)
              for k, spot in enumerate(spots)]
    nrow = max(1, offset + int(np.ceil(len(spots) / CUTOUT_COLUMNS)))
    stamp_in, gap_in, title_in = 1.9, 0.25, 0.32
    widths = []
    for c in range(CUTOUT_COLUMNS):
        widths += [stamp_in, stamp_in] + ([gap_in] if c < CUTOUT_COLUMNS - 1 else [])
    height = nrow * (stamp_in + title_in)
    fig = Figure(figsize=(sum(widths), height))
    grid_spec = fig.add_gridspec(nrow, len(widths), width_ratios=widths, left=0, right=1,
                                 bottom=0, top=1 - title_in / height, wspace=0.0,
                                 hspace=title_in / stamp_in)
    for r, c, spot in cells:
        a = _stamp(plane1, spot["x"], spot["y"], half) * 1e3
        b = _stamp(plane2, spot["x"], spot["y"], half) * 1e3
        limit = _stamp_limit(a, b, floor * 1e3)
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
        for j, data in enumerate((a, b)):
            ax = fig.add_subplot(grid_spec[r, c * 3 + j])
            ax.imshow(data, origin="lower", cmap="RdBu_r", norm=norm, aspect="auto")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(0.03, 0.04, str(j + 1), transform=ax.transAxes, fontsize=8, weight="bold")
            if j == 0:
                title = ("REFERENCE  " if spot is reference else "") + spot["title"]
                ax.set_title(title, fontsize=7, loc="left")
    fig.savefig(outname)
    return outname


def _source_residual_results(res_noise_images, skymodel, area_factor=None):
    """Plot ratios of source residuals and noise

    Parameters
    ----------
    res_noise: list
        List of dictionaries with residual images
    skymodel: file
        Tigger skymodel file to locate on source residuals
    area_factor : float
        Factor to multiply the beam area.

    Returns
    -------
    results : dict
        Dictionary of source residual properties from each residual image.

    """
    LOGGER.info("Plotting ratios of source residuals and noise")
    # Dictinary to store results
    results = dict()
    # Get beam size otherwise use default (6``).
    beam_default = (0.00151582804885738, 0.00128031965017612, 20.0197348935424)
    for images in res_noise_images:
        # Get label
        res_label1 = images[0]["label"]
        # Get residual image names
        res_image1 = images[0]["path"]
        res_image2 = images[1]["path"]
        # Data structure for residuals compared
        results[res_label1] = []
        # Get fits info
        fits_info = fitsInfo(res_image1)
        # Get beam size otherwise use default (~6``).
        beam_deg = fits_info["b_size"] if fits_info["b_size"] else beam_default
        # In case the images was not deconvloved also use default beam
        if beam_deg == (0.0, 0.0, 0.0):
            beam_deg = beam_default
        # Open residual images header
        res_hdu1 = fitsio.open(res_image1)
        res_hdu2 = fitsio.open(res_image2)
        # Get data from residual images
        res_data1 = res_hdu1[0].data
        res_data2 = res_hdu2[0].data
        # Plain 2D images (no freq/Stokes axes) are common, pad up to the
        # (1, 1, y, x) shape the indexing below assumes.
        while res_data1.ndim < 4:
            res_data1 = res_data1[np.newaxis]
        while res_data2.ndim < 4:
            res_data2 = res_data2[np.newaxis]
        # Load skymodel to get source positions
        model_lsm = Tigger.load(skymodel)
        # Get all sources in the model
        model_sources = model_lsm.sources
        # Data structure for each residuals to compare
        results[res_label1] = []
        # Get the number of frequency channels
        nchan1 = res_data1.shape[1] if res_data1.shape[0] == 1 else res_data1.shape[0]
        nchan2 = res_data2.shape[1] if res_data2.shape[0] == 1 else res_data2.shape[0]
        for model_source in model_sources:
            # Get phase centre Ra and Dec coordinates
            RA0 = model_lsm.ra0
            DEC0 = model_lsm.dec0
            # Get source Ra and Dec coordinates
            ra = model_source.pos.ra
            dec = model_source.pos.dec
            # Convert to degrees
            RA = rad2deg(ra)
            DEC = rad2deg(dec)
            # Remove any wraps
            if ra > np.pi:
                ra -= 2.0 * np.pi
            # Get distance from phase centre
            delta_phase_centre = angular_dist_pos_angle(RA0, DEC0, ra, dec)
            phase_dist_arcsec = rad2arcsec(delta_phase_centre[0])
            phase_centre_dist = phase_dist_arcsec / 3600.0
            # Get width of box around source
            width = int(deg2arcsec(beam_deg[0]) * area_factor)
            # Get a image slice around source
            imslice = get_box(fits_info["wcs"], (RA, DEC), width)
            # Get noise rms in the box around the point coordinate
            res1_area = res_data1[0, 0, :, :][imslice]
            res2_area = res_data2[0, 0, :, :][imslice]
            # Ignore empty arrays due to sources at the edge
            if not res1_area.size or not res2_area.size:
                continue
            res1_rms = res1_area.std()
            res2_rms = res2_area.std()
            # std() is sign-blind: a -24 mJy hole and a +24 mJy spike raise it
            # identically, so over-subtraction is invisible to it. Record the signed
            # statistics too, using the same definitions as residual_image_stats.
            res1_min = float(np.nanmin(res1_area))
            res2_min = float(np.nanmin(res2_area))
            res1_sum_neg = float(np.nansum(res1_area[res1_area < 0.0]))
            res2_sum_neg = float(np.nansum(res2_area[res2_area < 0.0]))
            # if image is cube then average along freq axis
            if nchan1 > 1:
                flux_rms1 = 0.0
                for frq_ax in range(nchan1):
                    # In case the first two axes are swapped
                    if res_data1.shape[0] == 1:
                        target_area1 = res_data1[0, frq_ax, :, :][imslice]
                    else:
                        target_area1 = res_data1[frq_ax, 0, :, :][imslice]
                    # Sum of all the fluxes
                    flux_rms1 += target_area1.std()
                # Get the average std and mean along all frequency channels
                res1_rms = flux_rms1 / float(nchan1)
            if nchan2 > 1:
                flux_rms2 = 0.0
                for frq_ax in range(nchan2):
                    # In case the first two axes are swapped
                    if res_data2.shape[0] == 1:
                        target_area2 = res_data2[0, frq_ax, :, :][imslice]
                    else:
                        target_area2 = res_data2[frq_ax, 0, :, :][imslice]
                    # Sum of all the fluxes
                    flux_rms2 += target_area2.std()
                # Get the average std and mean along all frequency channels
                res2_rms = flux_rms2 / float(nchan2)
            # Store all outputs in the results data structure
            results[res_label1].append(
                [
                    res1_rms * 1e0,
                    res2_rms * 1e0,
                    res1_rms / res2_rms * 1e0,
                    phase_centre_dist,
                    model_source.name,
                    model_source.flux.I,
                    res1_min,
                    res2_min,
                    res1_sum_neg,
                    res2_sum_neg,
                    # position, so a source can be located again without re-reading the
                    # catalogue by name - names are not guaranteed unique
                    float(RA),
                    float(DEC),
                ]
            )
    return results


def plot_aimfast_stats(fidelity_results_file, units="micro", prefix=""):
    """Plot stats results if more that one residual images where assessed"""

    with open(fidelity_results_file) as f:
        data = json.load(f)
    res_stats = dict()
    dr_stats = dict()
    for par, val in data.items():
        val_copy = val.copy()
        if ".fits" not in par and "models" not in val and type(val) is not list:
            for p, v in val.items():
                if type(v) is dict:
                    dr_stats[p] = v
                    val_copy.pop(p)
            res_stats[par] = val_copy
            res_stats[par]["NORM"] = res_stats[par]["NORM"][0]

    res_stats = dict(sorted(res_stats.items()))
    dr_stats = dict(sorted(dr_stats.items()))

    im_keys = []
    rms_values = []
    stddev_values = []
    mad_values = []
    max_values = []
    skew_values = []
    kurt_values = []
    norm_values = []
    for res_stat in res_stats:
        im_keys.append(res_stat.replace("-residual", ""))
        rms_values.append(res_stats[res_stat]["RMS"])
        stddev_values.append(res_stats[res_stat]["STDDev"])
        mad_values.append(res_stats[res_stat]["MAD"])
        max_values.append(res_stats[res_stat]["MAX"])
        skew_values.append(res_stats[res_stat]["SKEW"])
        kurt_values.append(res_stats[res_stat]["KURT"])
        norm_values.append(res_stats[res_stat]["NORM"])

    width = 400
    height = 300
    multiplier = FLUX_UNIT_SCALER[units][0]

    # Vriance plots
    variance_plotter = figure(
        x_range=im_keys,
        x_axis_label="Image",
        y_axis_label="Flux density (µJy)",
        width=width,
        height=height,
        title="Residual Variance",
    )
    variance_plotter.line(
        im_keys, np.array(stddev_values) * multiplier, legend_label="std", color="blue"
    )
    variance_plotter.line(
        im_keys, np.array(mad_values) * multiplier, legend_label="mad", color="red"
    )
    variance_plotter.line(
        im_keys, np.array(max_values) * multiplier, legend_label="max", color="green"
    )
    variance_plotter.title.align = "center"

    # Moment 3 & 4 plots
    mom34_plotter = figure(
        x_range=im_keys,
        x_axis_label="Image",
        y_axis_label="Value",
        width=width,
        height=height,
        title="Skewness & Kurtosis",
    )
    mom34_plotter.line(im_keys, skew_values, legend_label="Skewness", color="blue")
    mom34_plotter.line(im_keys, kurt_values, legend_label="kurtosis", color="red")
    mom34_plotter.title.align = "center"

    # Normality test plot
    normalised = np.array(norm_values) / norm_values[0]
    norm_plotter = figure(
        x_range=im_keys,
        x_axis_label="Image",
        y_axis_label="Value",
        width=width,
        height=height,
        title="Normality Tests",
    )
    norm_plotter.vbar(x=im_keys, top=normalised, width=0.9)
    # norm_plotter.y_range.start = 0
    norm_plotter.title.align = "center"

    # Dynamic Range plot
    dr_keys = []
    dr_values = []
    for dr_stat in dr_stats:
        dr_keys.append(dr_stat.replace("-model", ""))
        dr_values.append(dr_stats[dr_stat]["DR"])
    dr_plotter = figure(
        x_range=dr_keys,
        x_axis_label="Image",
        y_axis_label="Value",
        width=width,
        height=height,
        title="Dynamic Range",
    )
    dr_plotter.vbar(x=dr_keys, top=dr_values, width=0.9)
    # dr_plotter.y_range.start = 0
    dr_plotter.title.align = "center"
    outfile = "{}-stats-plot.html".format(prefix or "aimfast")
    output_file(outfile)
    save(column(row(variance_plotter, mom34_plotter), row(norm_plotter, dr_plotter)), title=outfile)


def plot_subimage_stats(
    fitsnames,
    centre_coords,
    sizes,
    htmlprefix="default",
    title_size="12pt",
    x_label_size="10pt",
    y_label_size="10pt",
    bar_label_size="15pt",
    units="micro",
    svg=False,
):
    """Plot subimages and stats"""
    output_dict = {}
    subplot_list = []
    plot_height = 300
    plot_width = 400
    for im in range(len(centre_coords)):
        im_subplot_list = []
        LOGGER.info(f"Making Subimage with centre pixels ({centre_coords[im]})")
        size = sizes[im]
        centre_coord = centre_coords[im]
        rx, ry = centre_coord[0], centre_coord[1]
        rx_0, ry_0 = int(rx - size / 2), int(ry - size / 2)
        for n, fitsname in enumerate(fitsnames):
            fitsinfo = fitsInfo(fitsname)
            subimage_data = get_subimage(fitsname, centre_coord, size)
            subimg_stats = image_stats(subimage_data, test_normality="normaltest")
            centre_str = ",".join([str(cc) for cc in centre_coord])
            sub_stats = {
                "RMS": round(subimg_stats["RMS"] * FLUX_UNIT_SCALER[units][0], DECIMALS),
                "STDDev": round(subimg_stats["STDDev"] * FLUX_UNIT_SCALER[units][0], DECIMALS),
                "MAD": round(subimg_stats["MAD"] * FLUX_UNIT_SCALER[units][0], DECIMALS),
                "MIN": round(subimg_stats["MIN"] * FLUX_UNIT_SCALER[units][0], DECIMALS),
                "MAX": round(subimg_stats["MAX"] * FLUX_UNIT_SCALER[units][0], DECIMALS),
                "SUM_NEG": round(subimg_stats["SUM_NEG"] * FLUX_UNIT_SCALER[units][0], DECIMALS),
                "SKEW": round(subimg_stats["SKEW"], DECIMALS),
                "KURT": round(subimg_stats["KURT"], DECIMALS),
                "NORM": round(subimg_stats["NORM"][0], DECIMALS),
                "UNITS": units,
            }
            output_dict[f"centre-{centre_str}-{n}"] = {fitsname: sub_stats}
            cols = ["Stats", f"Value ({FLUX_UNIT_SCALER[units][1]})"]
            stats = {
                "Stats": [
                    "RMS",
                    "STDDev",
                    "MAD",
                    "MIN",
                    "SUM_NEG",
                    "MAX",
                    "*SKEW",
                    "*KURT",
                    "*NORM",
                ],
                f"Value ({FLUX_UNIT_SCALER[units][1]})": [
                    sub_stats["RMS"],
                    sub_stats["STDDev"],
                    sub_stats["MAD"],
                    sub_stats["MIN"],
                    sub_stats["SUM_NEG"],
                    sub_stats["MAX"],
                    sub_stats["SKEW"],
                    sub_stats["KURT"],
                    sub_stats["NORM"],
                ],
            }

            source = ColumnDataSource(data=stats)
            columns = [TableColumn(field=x, title=x.capitalize()) for x in cols]
            dtab = DataTable(
                source=source, columns=columns, width=250, max_width=350, height=200, max_height=250
            )
            table_title = Div(text="Sub-image Statistics")
            table_title.align = "center"
            stats_table = column([table_title, dtab])

            plot_title = f"{fitsname.split('/')[-1].split('.')[0]} sub-image: {im + 1}"
            if len(im_subplot_list) > 0:
                s1 = im_subplot_list[0]
                subplot = figure(
                    title=plot_title,
                    x_axis_label="Right Ascension (deg)",
                    y_axis_label="Declination (deg)",
                    width=plot_width,
                    height=plot_height,
                    x_range=s1.x_range,
                    y_range=s1.y_range,
                    tooltips=[
                        ("(x, y)", "($x, $y)"),
                        (f"value ({FLUX_UNIT_SCALER[units][1]})", "@image"),
                    ],
                )
            else:
                # Initial column 1 plot
                subplot = figure(
                    title=plot_title,
                    x_axis_label="Right Ascension (deg)",
                    y_axis_label="Declination (deg)",
                    width=plot_width,
                    height=plot_height,
                    tooltips=[
                        ("(x, y)", "($x, $y)"),
                        (f"value ({FLUX_UNIT_SCALER[units][1]})", "@image"),
                    ],
                )

            # must give a vector of images
            subimage = subimage_data[0, 0, :, :]
            if svg:
                # Save subimages as svg
                try:
                    import matplotlib.pyplot as plt

                    wcs = fitsinfo["wcs"]
                    ax = plt.subplot(111, projection=wcs, slices=("x", "y", 0, 0))
                    shw = plt.imshow(
                        subimage * FLUX_UNIT_SCALER[units][0],
                        extent=[rx_0, rx_0 + size, ry_0, ry_0 + size],
                        vmin=-0.1,
                        vmax=1,
                    )
                    outname = fitsname.split(".fits")[0]
                    bar = plt.colorbar(shw)
                    plt.xlabel(
                        "Right Ascension (hours)", fontsize=float(x_label_size.split("pt")[0])
                    )
                    plt.ylabel("Declination (deg)", fontsize=float(y_label_size.split("pt")[0]))
                    bar.set_label(
                        f"Flux density ({FLUX_UNIT_SCALER[units][1]})",
                        fontsize=float(bar_label_size.split("pt")[0]),
                    )
                    plt.savefig(f"{outname}.svg")
                    print(f"{outname}.svg")
                except ImportError:
                    LOGGER.warn("SVGs are requested but matplotlib is not installed")
                    LOGGER.warn("RUN: pip install aimfast[svg_images]")

            subplot.image(
                image=[subimage * FLUX_UNIT_SCALER[units][0]],
                x=rx_0,
                y=ry_0,
                dw=size,
                dh=size,
                palette="Plasma11",
                level="image",
            )
            color_mapper = LinearColorMapper(
                palette="Plasma11",
                low=subimage.min() * FLUX_UNIT_SCALER[units][0],
                high=subimage.max() * FLUX_UNIT_SCALER[units][0],
            )
            color_bar = ColorBar(
                color_mapper=color_mapper,
                width=80,
                label_standoff=4,
                location=(0, 0),
                orientation="vertical",
            )
            color_bar_plot = figure(
                title=f"Flux Density ({FLUX_UNIT_SCALER[units][1]})",
                title_location="right",
                height=plot_height,
                width=8,
                toolbar_location=None,
                min_border=0,
                outline_line_color=None,
            )
            color_bar_plot.add_layout(color_bar, "right")
            color_bar_plot.title.align = "center"
            color_bar_plot.title.text_font_size = "10pt"
            im_subplot_list.append(subplot)
            im_subplot_list.append(stats_table)
        subplot_list.append(column(row(im_subplot_list)))
    output_file(f"{htmlprefix}_subimage_stats.html", title="subimage plots and stats")
    save(column(subplot_list))
    return output_dict


def get_source_properties_from_catalog(catalog_file):
    model = get_model(catalog_file)
    sources = model.sources
    source_properties = {}
    for source in sources:
        if "name" not in source_properties.keys():
            source_properties["name"] = [source.name]
        else:
            source_properties["name"].append(source.name)
        fluxes = source.get_attr("flux").strAttributes().split(",")
        for flux in fluxes:
            prop = flux.split("=")[0]
            val = float(flux.split("=")[1])
            if prop not in source_properties.keys():
                source_properties[prop] = [val]
            else:
                source_properties[prop].append(val)
        positions = source.get_attr("pos").strAttributes().split(",")
        for pos in positions:
            prop = pos.split("=")[0]
            if prop not in source_properties.keys():
                source_properties[prop] = [rad2deg(getattr(source.pos, prop))]
            else:
                source_properties[prop].append(rad2deg(getattr(source.pos, prop)))
        try:
            shapes = source.get_attr("shape").strAttributes().split(",")
        except AttributeError:
            shapes = ["ex=0", "ey=0", "pa=0", "ex_err=0", "ey_err=0", "pa_err=0"]
        for shape in shapes:
            prop = shape.split("=")[0]
            val = float(shape.split("=")[1])
            if prop not in source_properties.keys():
                source_properties[prop] = [val]
            else:
                source_properties[prop].append(val)
        try:
            spectrums = source.get_attr("spectrum").strAttributes().split(",")
            spectrums.append(f"spi_err={source.spi_error}")
        except AttributeError:
            spectrums = ["spi=999", "spi_err=999", "freq0=999"]
        for spectrum in spectrums:
            prop = spectrum.split("=")[0]
            val = float(spectrum.split("=")[1])
            if prop not in source_properties.keys():
                source_properties[prop] = [val]
            else:
                source_properties[prop].append(val)
    return source_properties


def _read_commented_ascii_catalog(catalog_file):
    header = None
    rows = []
    with open(catalog_file) as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#format:"):
                header = stripped[len("#format:") :].strip().split()
                continue
            if stripped.startswith("#"):
                continue
            rows.append(stripped.split())

    if not header or not rows:
        return None

    parsed_rows = []
    ncols = len(header)
    for tokens in rows:
        if len(tokens) < ncols:
            continue
        if len(tokens) > ncols:
            tokens = tokens[: ncols - 1] + [" ".join(tokens[ncols - 1 :])]
        parsed_rows.append(tokens)

    if not parsed_rows:
        return None

    return Table(rows=parsed_rows, names=header)


def _read_catalog_table(catalog_file):
    ext = os.path.splitext(catalog_file)[-1].lower()
    if ext == ".fits":
        return Table.read(catalog_file, format="fits")
    if ext == ".csv":
        return Table.read(catalog_file, format="ascii.csv")
    if ext == ".ecsv":
        return Table.read(catalog_file, format="ascii.ecsv")
    if ext == ".html":
        return Table.read(catalog_file, format="ascii.html")
    if ext in (".tab", ".tsv"):
        return Table.read(catalog_file, format="ascii.tab")

    commented_ascii = _read_commented_ascii_catalog(catalog_file)
    if commented_ascii is not None:
        return commented_ascii

    for catalog_format in (
        "ascii.commented_header",
        "ascii.fast_commented_header",
        "ascii.basic",
        "ascii.fast_basic",
        "ascii.no_header",
        "ascii.fast_no_header",
        "ascii.tab",
        "ascii.csv",
        "ascii.ecsv",
    ):
        try:
            return Table.read(catalog_file, format=catalog_format)
        except Exception:
            continue

    raise RuntimeError(f"Unable to read catalog file {catalog_file}")


def _table_source_properties(catalog_file):
    table = _read_catalog_table(catalog_file)
    source_properties = {column: table[column].tolist() for column in table.colnames}
    if "name" not in source_properties:
        source_properties["name"] = [f"SRC{index}" for index in range(len(table))]
    return source_properties


def _coerce_plot_values(values, column_name):
    coerced_values = []
    lower_name = (column_name or "").lower()
    is_ra_column = "ra" in lower_name or "right_ascension" in lower_name
    is_dec_column = "dec" in lower_name or "declination" in lower_name

    for value in values:
        if value is None:
            coerced_values.append(np.nan)
            continue
        if isinstance(value, (int, float, np.integer, np.floating)):
            coerced_values.append(float(value))
            continue

        text = str(value).strip()
        if not text:
            coerced_values.append(np.nan)
            continue

        try:
            coerced_values.append(float(text))
            continue
        except Exception:
            pass

        if ":" in text:
            try:
                if is_ra_column:
                    coerced_values.append(Angle(text, unit=u.hourangle).degree)
                elif is_dec_column:
                    coerced_values.append(Angle(text, unit=u.deg).degree)
                else:
                    coerced_values.append(Angle(text).degree)
                continue
            except Exception:
                coerced_values.append(np.nan)
                continue

        coerced_values.append(np.nan)

    return coerced_values


def _resolve_catalog_column(column_name, available_columns, catalog_file):
    if column_name is None:
        return None
    if str(column_name).isdigit():
        column_index = int(column_name)
        if column_index < 0 or column_index >= len(available_columns):
            raise IndexError(f"Column index {column_index} out of range for {catalog_file}")
        return available_columns[column_index]
    if column_name not in available_columns:
        raise KeyError(f"Column {column_name} not found in {catalog_file}")
    return column_name


def _link_table_selection_to_plot(table_source, plot_source):
    table_source.selected.js_on_change(
        "indices",
        CustomJS(
            args=dict(plot_source=plot_source),
            code="""
                plot_source.selected.indices = cb_obj.indices.slice();
                plot_source.change.emit();
            """,
        ),
    )


def plot_model_columns(
    catalog_file,
    x,
    y,
    x_err=None,
    y_err=None,
    svg=False,
    x_label=None,
    y_label=None,
    title=None,
    html_prefix=None,
    title_size="16pt",
    x_label_size="12pt",
    y_label_size="12pt",
    legend_size="10pt",
    xmajor_size="12pt",
    ymajor_size="12pt",
    units="micro",
):
    """Plot catalog columns including their uncertainties"""
    width, height = 800, 800
    if "lsm.html" in catalog_file:
        source_properties = get_source_properties_from_catalog(catalog_file)
    else:
        source_properties = _table_source_properties(catalog_file)

    available_columns = list(source_properties.keys())
    x = _resolve_catalog_column(x, available_columns, catalog_file)
    y = _resolve_catalog_column(y, available_columns, catalog_file)
    if x_err:
        x_err = _resolve_catalog_column(x_err, available_columns, catalog_file)
    if y_err:
        y_err = _resolve_catalog_column(y_err, available_columns, catalog_file)

    plot_source_properties = dict(source_properties)
    plot_source_properties[x] = _coerce_plot_values(source_properties[x], x)
    plot_source_properties[y] = _coerce_plot_values(source_properties[y], y)
    if x_err:
        plot_source_properties[x_err] = _coerce_plot_values(source_properties[x_err], x_err)
    if y_err:
        plot_source_properties[y_err] = _coerce_plot_values(source_properties[y_err], y_err)

    bokeh_source = ColumnDataSource(data=plot_source_properties)
    x_y_plotter = figure(
        x_axis_label=x if not x_label else x_label,
        y_axis_label=y if not y_label else y_label,
        width=width,
        height=height,
        # tools=TOOLS,
        title=f"{Path(catalog_file).stem} {x.upper()} vs {y.upper()}" if not title else title,
    )
    x_y_plotter.scatter(
        x,
        y,
        source=bokeh_source,
        name="x_y_data",
        selection_color="firebrick",
        nonselection_alpha=0.15,
        nonselection_line_alpha=0.15,
    )
    x_y_plotter.title.align = "center"
    x_y_plotter.title.text_font_size = title_size
    x_y_plotter.xaxis.axis_label_text_font_size = x_label_size
    x_y_plotter.yaxis.axis_label_text_font_size = y_label_size
    # x_y_plotter.legend.label_text_font_size = legend_size
    x_y_plotter.xaxis.major_label_text_font_size = xmajor_size
    x_y_plotter.yaxis.major_label_text_font_size = ymajor_size
    x_y_plotter.axis.axis_label_text_font_style = "normal"
    if x in ["RA", "ra"]:
        x_y_plotter.x_range.flipped = True
    elif y in ["RA", "ra"]:
        x_y_plotter.y_range.flipped = True
    # Attaching the hover object with labels
    tool_values = []
    for p in source_properties.keys():
        tool_values.append((p, f"@{p}"))
    x_y_plotter.add_tools(HoverTool(tooltips=tool_values))
    # create the coordinates for the errorbars
    err_xs = []
    err_ys = []
    xs = source_properties[x]
    ys = source_properties[y]
    if x_err:
        xerrs = source_properties[x_err]
        for x, y, xerr in zip(xs, ys, xerrs):
            err_xs.append((x - xerr, x + xerr))
            err_ys.append((y, y))
        x_y_plotter.multi_line(err_xs, err_ys, color="red")
    if y_err:
        yerrs = source_properties[y_err]
        for x, y, yerr in zip(xs, ys, yerrs):
            err_xs.append((x, x))
            err_ys.append((y - yerr, y + yerr))
        x_y_plotter.multi_line(err_xs, err_ys, color="red")
    column_list = source_properties.keys()
    bokeh_source_table = ColumnDataSource(data=source_properties)
    columns = [TableColumn(field=col, title=col) for col in column_list]
    dtab = DataTable(
        source=bokeh_source_table,
        columns=columns,
        width=width,
        max_width=width + 50,
        height=height,
        max_height=width + 50,
    )
    _link_table_selection_to_plot(bokeh_source_table, bokeh_source)
    table_title = Div(text="Source Table")
    table_title.align = "center"
    source_table = column([table_title, dtab])

    LOGGER.info(f"Total number of sources: {len(next(iter(source_properties.values()), []))}")
    if not html_prefix:
        output_file_name = f"{Path(catalog_file).stem}_column_properties.html"
    else:
        output_file_name = f"{html_prefix}.html"
    LOGGER.info(f"Saving results in {output_file_name}")
    output_file(output_file_name)
    save(row(source_table, x_y_plotter))
    if svg:
        x_y_plotter.output_backend = "svg"
        prefix = ".".join(output_file_name.split(".")[:-1])
        export_svgs(x_y_plotter, filename=f"{prefix}.svg")


def plot_model_data(catalog_file, html_prefix=""):
    """Plotting catalog table"""
    width, height = 1000, 2000
    if "lsm.html" in catalog_file:
        source_properties = get_source_properties_from_catalog(catalog_file)
    else:
        source_properties = _table_source_properties(catalog_file)
    column_list = source_properties.keys()
    bokeh_source_table = ColumnDataSource(data=source_properties)
    columns = [TableColumn(field=col, title=col) for col in column_list]
    dtab = DataTable(
        source=bokeh_source_table,
        columns=columns,
        width=width,
        max_width=width + 50,
        height=height,
        max_height=width + 50,
    )
    table_title = Div(text="Source Table")
    table_title.align = "center"
    source_table = column([table_title, dtab])

    LOGGER.info(f"Total number of sources: {len(next(iter(source_properties.values()), []))}")
    print(html_prefix)
    if not html_prefix:
        output_file_name = f"{Path(catalog_file).stem}_column_properties.html"
    else:
        output_file_name = f"{html_prefix}.html"
    LOGGER.info(f"Saving results in {output_file_name}")
    output_file(output_file_name)
    save(source_table)


def get_sf_params(configfile):
    import yaml

    with open(r"{}".format(configfile)) as file:
        sf_parameters = yaml.load(file, Loader=yaml.FullLoader)
    return sf_parameters


def apply_sf_cli_overrides(
    sf_params, sourcery=None, restored_image=None, threshold=None, ncpu=None,
    flood_threshold=None
):
    sf_names = ("pybdsf", "aegean", "breizorro")
    selected = sourcery

    if selected:
        for name in sf_names:
            if name in sf_params:
                sf_params[name]["enable"] = name == selected
    else:
        selected = next((name for name in sf_names if sf_params.get(name, {}).get("enable")), None)

    if restored_image and selected in sf_params:
        sf_params[selected]["filename"] = restored_image

    if threshold is not None and selected in sf_params:
        # -t/--threshold means the DETECTION threshold for every finder, i.e. the level a
        # source peak must exceed to be found at all. Each finder spells that differently:
        #   pybdsf    thresh_pix  - island peak threshold in sigma
        #   aegean    seedclip    - the clipping value for SEEDING islands
        #   breizorro threshold   - flux detection threshold
        # aegean's floodclip is NOT the detection threshold: it only controls how far an
        # island grows around a peak already detected at seedclip. Mapping -t to floodclip
        # (as this previously did) left detection at aegean's default while silently
        # shrinking islands, so "same threshold, three finders" was not like-for-like.
        if selected == "pybdsf":
            sf_params[selected]["thresh_pix"] = threshold
        elif selected == "aegean":
            sf_params[selected]["seedclip"] = threshold
        elif selected == "breizorro":
            sf_params[selected]["threshold"] = threshold

    if flood_threshold is not None and selected in sf_params:
        if selected == "pybdsf":
            sf_params[selected]["thresh_isl"] = flood_threshold
        elif selected == "aegean":
            sf_params[selected]["floodclip"] = flood_threshold

    if ncpu is not None and selected in sf_params:
        if selected == "pybdsf":
            sf_params[selected]["ncores"] = ncpu
        elif selected == "aegean":
            sf_params[selected]["cores"] = ncpu
        elif selected == "breizorro":
            sf_params[selected]["ncpu"] = ncpu

    return sf_params, selected


def _resolve_compare_source_finders(sourcery, pair_count):
    if sourcery is None:
        source_finders = ["pybdsf"]
    elif isinstance(sourcery, str):
        source_finders = [sourcery]
    else:
        source_finders = list(sourcery)

    if len(source_finders) == 1:
        return source_finders * (pair_count * 2)

    if len(source_finders) == 2:
        return source_finders * pair_count

    expected = pair_count * 2
    if len(source_finders) >= expected:
        return source_finders[:expected]

    return [source_finders[0], source_finders[-1]] * pair_count


def source_finding(sf_params, sf=None, mappings=None, outdir=None):
    """Run configured source finder and ensure a Tigger .lsm.html is produced.

    Parameters
    ----------
    sf_params: dict
        Source finder parameters from config
    sf: str
        Optional selected source finder key
    mappings: dict
        Optional column mappings for conversion (flux/position)
    outdir: str
        Optional directory to write output catalogs to (default: next to
        the input image). Ignored for a finder if its config already sets
        an explicit output path (pybdsf's ``outfile``, breizorro's
        ``outcatalog``, aegean's ``table``).

    """
    if outdir:
        os.makedirs(outdir, exist_ok=True)
    outfile = None
    aegean_sf = sf_params.pop("aegean", {"enable": False})
    pybd_sf = sf_params.pop("pybdsf", {"enable": False})
    breizorro_sf = sf_params.pop("breizorro", {"enable": False})
    enable_aegean = aegean_sf.pop("enable")
    enable_pybdsf = pybd_sf.pop("enable")
    enable_breizorro = breizorro_sf.pop("enable")
    if enable_pybdsf or sf in ["pybdsf"]:
        filename = pybd_sf["filename"]
        LOGGER.info(f"Running pybdsf source finder on image: {filename}")
        outfile = bdsf(filename, pybd_sf, LOGGER, outdir=outdir)
    elif enable_aegean or sf in ["aegean"]:
        filename = aegean_sf["filename"]
        LOGGER.info(f"Running aegean source finder on image: {filename}")
        outfile = aegean(filename, aegean_sf, LOGGER, outdir=outdir)
    elif enable_breizorro or sf in ["breizorro"]:
        filename = breizorro_sf["filename"]
        LOGGER.info(f"Running breizorro source finder on image: {filename}")
        outfile = breizorro(filename, breizorro_sf, LOGGER, outdir=outdir)
    else:
        LOGGER.warn(f"{WARNING}No source finder selected.{ENDC}")
    # Try to produce a Tigger .lsm.html model alongside native output.
    if outfile:
        # If the source-finder already returned a tigger lsm, keep it
        if outfile.endswith(".lsm.html"):
            return outfile

        lsm_path = os.path.splitext(outfile)[0] + ".lsm.html"
        try:
            model = get_model(outfile)
            if not os.path.exists(lsm_path):
                model.save(lsm_path)
            LOGGER.info("Created Tigger model: %s", lsm_path)
            return lsm_path
        except Exception as exc:
            LOGGER.warning("Failed to load source-finder output as a Tigger model: %s", exc)
            raise RuntimeError("Failed to generate lsm.html from source-finder output.")
    return outfile


def get_argparser():
    """Get argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Examine radio image fidelity and source recovery by obtaining: \n"
            "- The four (4) moments of a residual image \n"
            "- The Dynamic range in restored image \n"
            "- Comparing the fits images by running source finder \n"
            "- Comparing the tigger models and online catalogs (NVSS, SUMSS) \n"
            "- Comparing the on source/random residuals to noise \n"
            "- Comparing residual stats from sub-images"
        )
    )
    subparser = parser.add_subparsers(dest="subcommand")
    sf = subparser.add_parser("source-finder")
    sf.add_argument(
        "-c",
        "--config",
        dest="config",
        help="Config file to run source finder of choice (YAML format)",
    )
    sf.add_argument(
        "-gc",
        "--generate-config",
        dest="generate",
        help="Genrate config file to run source finder of choice",
    )
    sf.add_argument(
        "-sf",
        "--source-finder",
        dest="sf_sourcery",
        choices=("aegean", "pybdsf", "breizorro"),
        help="Source finder to run and override from config",
    )
    sf.add_argument(
        "-r",
        "--restored-image",
        dest="sf_restored",
        help="Image file to run source finder on (overrides YAML filename)",
    )
    sf.add_argument(
        "-t",
        "--threshold",
        dest="sf_thresh",
        type=float,
        help="Threshold override for selected source finder",
    )
    sf.add_argument(
        "-ft",
        "--flood-threshold",
        dest="sf_flood",
        type=float,
        help="Island-growth threshold override for selected source finder",
    )
    sf.add_argument(
        "-j",
        "--ncpu",
        dest="sf_ncpu",
        type=int,
        help="Number of CPU cores to use for selected source finder",
    )
    sf.add_argument(
        "-od",
        "--outdir",
        dest="sf_outdir",
        help="Directory to write source-finder output catalogs to "
        "(default: next to the input image)",
    )
    argument = partial(parser.add_argument)
    argument(
        "-v",
        "--version",
        action="version",
        version="{0:s} version {1:s}".format(parser.prog, _version),
    )
    argument(
        "-j",
        "--ncpu",
        dest="ncpu",
        type=int,
        help="Number of CPU cores to use for source finders during compare-images",
    )
    # Inputs to analyse
    argument(
        "--compare-models",
        dest="models",
        nargs=2,
        action="append",
        help="List of tigger model (text/lsm.html) files to compare \n"
        "e.g. --compare-models model1.lsm.html model2.lsm.html",
    )
    argument(
        "--compare-images",
        dest="images",
        nargs=2,
        action="append",
        help="List of restored image (fits) files to compare. \n"
        "Note that this will initially run a source finder. \n"
        "e.g. --compare-images image1.fits image2.fits",
    )
    argument(
        "--compare-online",
        dest="online",
        nargs=1,
        action="append",
        help="List of catalog models (html/ascii, fits) restored image (fits)"
        " files to compare with online catalog. \n"
        "e.g. --compare-online image1.fit",
    )
    argument(
        "--compare-residuals",
        dest="noise",
        nargs=2,
        action="append",
        help="List of noise-like (fits) files to compare \n"
        "e.g. --compare-residuals residual1.fits residual2.fits",
    )
    argument(
        "--compare-residual-subimages",
        dest="subimage_noise",
        nargs="+",
        action="append",
        help="List of noise-like (fits) files to compare \n"
        "e.g. --compare-residuals residual1.fits residual2.fits",
    )
    argument(
        "--sort-sources",
        dest="sort_sources",
        choices=SOURCE_SORT_CHOICES,
        default="distance",
        help="Order sources along the x axis of the residual comparison plot "
        "(default: distance from the phase centre)",
    )
    argument(
        "-catalog",
        "--tigger-model",
        dest="model",
        help="Name of the tigger model lsm.html file or any supported catalog",
    )
    argument(
        "--restored-image",
        dest="restored",
        help="Name of the restored image fits file (also used as background overlay in catalog comparison plots)",
    )
    argument(
        "-psf",
        "--psf-image",
        dest="psf",
        help="Name of the point spread function file or psf size in arcsec",
    )
    argument("--residual-image", dest="residual", help="Name of the residual image fits file")
    argument("--mask-image", dest="mask", help="Name of the mask image fits file")
    argument(
        "-fdr",
        "--fidelity-results",
        dest="json",
        help="aimfast fidelity results file (JSON format)",
    )
    argument(
        "-reg", "--input-regions", dest="reg", help="Region file with regions to generate stats)"
    )
    # Source finding
    argument(
        "-c",
        "--config",
        dest="config",
        help="Config file to run source finder of choice (YAML format)",
    )
    argument(
        "-sf",
        "--source-finder",
        dest="sourcery",
        choices=("aegean", "breizorro", "pybdsf"),
        nargs="+",
        default=["pybdsf"],
        help=(
            "Source finder(s) to run if comparing restored images. "
            "Use one value to reuse for every image, two values to reuse "
            "the first and second finder for every pair, or 2*N values to "
            "assign a finder per image in each pair."
        ),
    )
    argument(
        "--sf-threshold",
        dest="sf_threshold",
        type=float,
        help="Threshold override for the source finder(s) run by --compare-images "
        "(thresh_pix for pybdsf, floodclip for aegean, threshold for breizorro).",
    )
    # Online catalog query
    argument(
        "--online-catalog-name", dest="catalog_name", help="Prefix of output catalog file name"
    )
    argument(
        "-oc",
        "--online-catalog",
        dest="online_catalog",
        choices=("sumss", "nvss", "racs-low", "racs-mid", "racs-high", "vlass"),
        default="nvss",
        help="Online catalog to compare local image/model. sumss (843MHz), "
        "nvss (1.4GHz, Dec>-40 only), racs-low (887.5MHz), racs-mid "
        "(1367.5MHz), racs-high (1655.5MHz), all full Southern-sky; "
        "vlass (2-4GHz S-band, Dec>-40 only).",
    )
    argument(
        "-ptc",
        "--centre_coord",
        dest="centre_coord",
        default="0:0:0, -30:0:0",
        help="Centre of online catalog to compare local image/model \n"
        'in "RA hh:mm:ss, Dec deg:min:sec".',
    )
    argument(
        "-w",
        "--width",
        dest="width",
        help="Field of view width to querry online catalog in degrees.e.g. -w 3.0d",
    )
    # Image stats parameters
    argument(
        "--normality-test",
        dest="test_normality",
        choices=("shapiro", "normaltest"),
        help="Name of model to use for normality testing. \n"
        "options: [shapiro, normaltest] \n"
        "NB: normaltest is the D`Agostino",
    )
    argument(
        "-dr", "--data-range", dest="data_range", help="Data range to perform normality testing"
    )
    argument(
        "-thresh",
        "--threshold",
        dest="thresh",
        help="Get stats of channels with pixel flux above thresh in Jy/Beam. \n"
        "Also this can be used to filter out sources from online catalog",
    )
    argument(
        "-chans",
        "--channels",
        dest="channels",
        help='Get stats of specified channels e.g. "10~20;100~1000"',
    )
    argument(
        "-cps",
        "--centre-pixels-size",
        dest="centre_pix_size",
        nargs="+",
        action="append",
        help="List of subimage centre pixels and their sizes to compute stats. \n"
        "e.g. 500,500,20 200,10,5",
    )
    # Formatting
    argument(
        "-dp", "--data-points", dest="points", help="Data points to sample the residual/noise image"
    )
    argument(
        "-fp",
        "--flux-plot",
        dest="fluxplot",
        default="log",
        choices=("log", "snr", "inout"),
        help="Type of plot for flux comparison of the two catalogs",
    )
    argument(
        "-fss",
        "--flux-sigma-shade",
        dest="flux_sigma_shade",
        action="store_true",
        help="Shade a +/-1 sigma band around the flux comparison fit line, showing the "
        "(error-weighted) scatter of the data around the trend, not the formal "
        "uncertainty on the fit parameters themselves.",
    )
    argument(
        "-cr",
        "--combined-report",
        dest="combined_report",
        action="store_true",
        help="Combine plots into a single tabbed html report instead of separate files: "
        "flux and position for catalogue comparisons (CrossMatchReport.html), noise "
        "ratio and cutouts for --compare-residuals (ResidualReport.html).",
    )
    argument(
        "-hlfe",
        "--hide-large-flux-errors",
        dest="hide_large_flux_errors",
        action="store_true",
        help="Start the flux plot with error bars hidden for any point whose "
        "flux error exceeds its own value (still shown as their own "
        "click-to-hide legend entry, 'Errors (>100%%)', on the flux "
        "figure, just starts hidden instead of shown). The point itself "
        "is always plotted either way; the fit is unaffected regardless "
        "(already down-weighted).",
    )
    argument(
        "-units",
        "--units",
        dest="units",
        default="jansky",
        choices=("jansky", "milli", "micro", "nano"),
        help="Units to represent the results",
    )
    argument(
        "-deci",
        "--decimals",
        dest="deci",
        default=2,
        help="Number of decimal places to round off results",
    )
    argument(
        "-oa",
        "--only-off-axis",
        dest="off_axis",
        default=None,
        help="Plot only cross-matched sources with distance from the phase centre"
        " less than this value",
    )
    argument(
        # No single-dash "-refpos" alias: argparse resolves abbreviations against the
        # main parser before dispatching to a subcommand, so any second "-r*" option
        # makes the source-finder subcommand's "-r" ambiguous with "-reg".
        "--reference-position",
        dest="ref_position",
        default=None,
        help="Sky position 'RA,DEC', in decimal degrees or sexagesimal. For dynamic range: "
        "measure there instead of at this image's own peak. Pin this to the same value "
        "across images so their DR values are measured at the same place and are "
        "therefore comparable (a peeled or subtracted source otherwise moves the peak, "
        "silently relocating the measurement). For --compare-residuals: add a cutout "
        "pair at that position, marked on the side-by-side map.",
    )
    argument(
        "-af",
        "--area-factor",
        dest="factor",
        type=float,
        default=2,
        help="Factor to multiply the beam area to get target peak area",
    )
    argument(
        "-fov",
        "--fov-factor",
        dest="fov_factor",
        type=float,
        default=0.9,
        help="Factor to multiply the field of view for random points. i.e. 0.0-1.0",
    )
    argument(
        "-tol",
        "--tolerance",
        dest="tolerance",
        type=float,
        default=1.0,
        help="Tolerance to cross-match sources in arcsec",
    )
    argument(
        "-as",
        "--all-source",
        dest="all",
        default=False,
        action="store_true",
        help="Compare all sources irrespective of shape, otherwise only "
        "point-like sources are compared",
    )
    argument(
        "-sl",
        "--shape-limit",
        dest="shape_limit",
        type=float,
        default=16.0,
        help="Cross-match only sources with a maj-axis equal or less than this value",
    )
    argument(
        "--label",
        help="Use this label instead of the FITS image path when saving data as JSON file",
    )
    # Plot labelling for basic catalog plotting
    argument("-x", "--x-col-data", dest="x_col", help="Catalog column name to plot on the x-axis")
    argument("-y", "--y-col-data", dest="y_col", help="Catalog column name to plot on the y-axis")
    argument(
        "-x-err",
        "--x-col-err-data",
        dest="x_col_err",
        help="Catalog column name to plot error data on the x-axis",
    )
    argument(
        "-y-err",
        "--y-col-err-data",
        dest="y_col_err",
        help="Catalog column name to plot error data on the y-axis",
    )
    argument("-x-label", "--x-label", dest="x_label", help="x-axis labels for the plot")
    argument("-y-label", "--y-label", dest="y_label", help="y-axis labels for the plots")
    argument("-title", "--plot-title", dest="title", help="Title label for the basic catalog plot")
    # Plot labelling for the flux comparison plotting
    argument(
        "-fx", "--flux-xlabels", dest="fxlabels", nargs="+", help="x-axis labels for the Flux plots"
    )
    argument(
        "-fy", "--flux-ylabels", dest="fylabels", nargs="+", help="y-axis labels for the Flux plots"
    )
    argument(
        "-ftitle",
        "--flux-plot-title",
        dest="ftitles",
        nargs="+",
        help="Title labels for the Flux plots",
    )
    # Additional flux/position axis mappings for non-lsm catalogs
    argument(
        "--flux-xaxis",
        dest="flux_xaxis",
        help="Column name for flux (x-axis) when providing non-lsm catalogs",
    )
    argument(
        "--flux-yaxis",
        dest="flux_yaxis",
        help="Column name for flux (y-axis) when providing non-lsm catalogs",
    )
    argument(
        "--flux-err-xaxis",
        dest="flux_err_xaxis",
        help="Column name for flux error (x-axis) when providing non-lsm catalogs",
    )
    argument(
        "--flux-err-yaxis",
        dest="flux_err_yaxis",
        help="Column name for flux error (y-axis) when providing non-lsm catalogs",
    )
    # Plot labelling for the position (comparison & overlay) plotting
    argument(
        "-px1",
        "--position-xlabels1",
        dest="pxlabels1",
        nargs="+",
        help="x-axis labels for the position plots",
    )
    argument(
        "-py1",
        "--position-ylabels1",
        dest="pylabels1",
        nargs="+",
        help="y-axis labels for the comparison position plots",
    )
    argument(
        "-ptitle1",
        "--position-plot-title1",
        dest="ptitles1",
        nargs="+",
        help="Title labels for the comparison position  plots",
    )
    argument(
        "-px2",
        "--position-xlabels2",
        dest="pxlabels2",
        nargs="+",
        help="x-axis labels for the overlay position plots",
    )
    argument(
        "-py2",
        "--position-ylabels2",
        dest="pylabels2",
        nargs="+",
        help="y-axis labels for the overlay position plots",
    )
    argument(
        "-ptitle2",
        "--position-plot-title2",
        dest="ptitles2",
        nargs="+",
        help="Title labels for the overlay position plots",
    )
    # Position column mappings for non-lsm catalogs (per comparison catalog)
    argument(
        "--position1-ra",
        dest="position1_ra",
        help="Column name for RA (or longitude) in the first comparison catalog",
    )
    argument(
        "--position1-dec",
        dest="position1_dec",
        help="Column name for DEC (or latitude) in the first comparison catalog",
    )
    argument(
        "--position1-ra-err",
        dest="position1_ra_err",
        help="Column name for RA error in the first comparison catalog",
    )
    argument(
        "--position1-dec-err",
        dest="position1_dec_err",
        help="Column name for DEC error in the first comparison catalog",
    )
    argument(
        "--position2-ra",
        dest="position2_ra",
        help="Column name for RA (or longitude) in the second comparison catalog",
    )
    argument(
        "--position2-dec",
        dest="position2_dec",
        help="Column name for DEC (or latitude) in the second comparison catalog",
    )
    argument(
        "--position2-ra-err",
        dest="position2_ra_err",
        help="Column name for RA error in the second comparison catalog",
    )
    argument(
        "--position2-dec-err",
        dest="position2_dec_err",
        help="Column name for DEC error in the second comparison catalog",
    )
    # Plot labelling sizes for all plots
    argument(
        "-bar-major-size",
        "--colorbar-major-labels-size",
        dest="bar_major_size",
        default="12pt",
        help="x-axis label size for plots",
    )
    argument(
        "-bar-size",
        "--colorbar-labels-size",
        dest="barsize",
        default="14pt",
        help="x-axis label size for plots",
    )
    argument(
        "-x-size",
        "--xlabels-size",
        dest="xsize",
        default="14pt",
        help="x-axis label size for plots",
    )
    argument(
        "-y-size",
        "--ylabels-size",
        dest="ysize",
        default="14pt",
        help="y-axis label size for plots",
    )
    argument(
        "-x-maj-size",
        "--x-major-labels-size",
        dest="xmaj_size",
        default="12pt",
        help="x-axis major label size for plots",
    )
    argument(
        "-y-maj-size",
        "--y-mojar-labels-size",
        dest="ymaj_size",
        default="12pt",
        help="y-axis major label size for plots",
    )
    argument(
        "-legend-size",
        "--legend-font-size",
        dest="legsize",
        default="14pt",
        help="Label size for legends on the plots",
    )
    argument(
        "-title-size",
        "--plot-title-size",
        dest="tsize",
        default="18pt",
        help="Title label size for plots",
    )
    # Outputs
    argument("--html-prefix", dest="htmlprefix", help="Prefix of output html files. Default: None.")
    argument("--outfile", help="Name of output file name. Default: fidelity_results.json")
    argument(
        "-svg",
        "--save-svg",
        dest="svg",
        default=False,
        action="store_true",
        help="Save plots in SVG format.",
    )
    return parser


def parse_args(argv=None):
    """Parse the command line, giving a subcommand's arguments only to its own parser.

    argparse classifies every token against the main parser before dispatching, and
    single-dash options match by prefix there regardless of allow_abbrev. So
    source-finder's -t matched -thresh, -tol, -title and -title-size and failed as
    ambiguous, and its -r broke as soon as a second "-r*" option existed. Parsing the
    subcommand's tokens with its own parser avoids the whole class. The result is laid
    over the main parser's defaults, which the rest of main() still reads.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = get_argparser()
    subparsers = next(
        (a.choices for a in parser._actions if isinstance(a, argparse._SubParsersAction)), {}
    )
    position = None
    i = 0
    while i < len(argv):
        token = argv[i]
        if token == "--":
            break
        option = parser._parse_optional(token)
        if option is None:
            if token in subparsers:
                position = i
            break
        if isinstance(option, list):
            if len(option) != 1:
                return parser.parse_args(argv)
            option = option[0]
        action, explicit_arg = option[0], option[-1]
        i += 1
        if action is None or explicit_arg is not None:
            continue
        count = action.nargs
        if count is None or count == "?":
            count = 1
        elif count in ("+", "*"):
            count = len(argv)
        while count and i < len(argv):
            if argv[i] == "--" or parser._parse_optional(argv[i]) is not None:
                break
            i += 1
            count -= 1
    if position is None:
        return parser.parse_args(argv)
    args = parser.parse_args(argv[:position])
    subparsers[argv[position]].parse_args(argv[position + 1:], namespace=args)
    args.subcommand = argv[position]
    return args


def main():
    """Main function."""
    LOGGER.info("Welcome to AIMfast")
    LOGGER.info(f"Version: {_version}")
    _command = " ".join(sys.argv)
    LOGGER.info(f"Command: {_command}")
    output_dict = dict()
    args = parse_args()
    # Print default args
    LOGGER.info(" ".join(f"{k}={v}" for k, v in vars(args).items()))
    DECIMALS = args.deci
    svg = args.svg

    def _catalog_mappings(index):
        position_ra = getattr(args, f"position{index}_ra", None)
        position_dec = getattr(args, f"position{index}_dec", None)
        position_ra_err = getattr(args, f"position{index}_ra_err", None)
        position_dec_err = getattr(args, f"position{index}_dec_err", None)
        if not any([position_ra, position_dec, position_ra_err, position_dec_err]):
            return None
        mappings = {}
        if position_ra:
            mappings["position_xaxis"] = position_ra
        if position_dec:
            mappings["position_yaxis"] = position_dec
        if position_ra_err:
            mappings["position_err_xaxis"] = position_ra_err
        if position_dec_err:
            mappings["position_err_yaxis"] = position_dec_err
        return mappings

    compare_model_mappings = [_catalog_mappings(1), _catalog_mappings(2)]
    # Build optional column mappings from CLI for conversion of non-lsm catalogs
    mappings = {
        "flux_xaxis": getattr(args, "flux_xaxis", None),
        "flux_yaxis": getattr(args, "flux_yaxis", None),
        "flux_err_xaxis": getattr(args, "flux_err_xaxis", None),
        "flux_err_yaxis": getattr(args, "flux_err_yaxis", None),
        "name": None,
    }
    if args.subcommand:
        if args.generate:
            generate_default_config(args.generate)
        configfile = args.config
        if not configfile:
            configfile = "default_sf_config.yml"
            generate_default_config(configfile)
        sf_params = get_sf_params(configfile)
        sf_params, selected_sf = apply_sf_cli_overrides(
            sf_params,
            sourcery=args.sf_sourcery,
            restored_image=args.sf_restored,
            threshold=args.sf_thresh,
            flood_threshold=args.sf_flood,
            ncpu=args.sf_ncpu,
        )
        source_finding(sf_params, selected_sf, mappings=mappings, outdir=args.sf_outdir)
    elif args.json:
        plot_aimfast_stats(args.json, prefix=args.htmlprefix)
    elif (
        not args.residual
        and not args.restored
        and not args.model
        and not args.models
        and not args.noise
        and not args.images
        and not args.subimage_noise
        and not args.online
        and not args.json
    ):
        LOGGER.warn(f"{R}No arguments file(s) provided.{W}")
        LOGGER.warn(f"{R}Or 'aimfast -h' for arguments.{W}")

    if args.label:
        residual_label = "{0:s}-residual".format(args.label)
        restored_label = "{0:s}-restored".format(args.label)
        model_label = "{0:s}-model".format(args.label)
    else:
        residual_label = args.residual
        restored_label = args.restored
        model_label = args.model

    if args.model and args.x_col and args.y_col:
        plot_model_columns(
            args.model,
            args.x_col,
            args.y_col,
            args.x_col_err,
            args.y_col_err,
            x_label=args.x_label,
            y_label=args.y_label,
            title=args.title,
            title_size=args.tsize,
            x_label_size=args.xsize,
            y_label_size=args.ysize,
            legend_size=args.legsize,
            xmajor_size=args.xmaj_size,
            ymajor_size=args.ymaj_size,
            units=args.units,
            html_prefix=args.htmlprefix,
        )

    if args.model and not args.noise and args.residual:
        if not args.residual:
            raise RuntimeError(f"{R}Please provide residual fits file{W}")

        if args.psf:
            psf_val = args.psf.replace(".", "", 1)
            if psf_val.isdigit():
                psf_size = float(args.psf)
            else:
                psf_size = measure_psf(args.psf)
        else:
            psf_size = 6
            LOGGER.warning(
                f"{R}Please provide psf fits file or psf size.\n"
                "Otherwise a default beam size of six (~6``) asec "
                f"is used{W}"
            )

        if args.factor:
            DR = model_dynamic_range(args.model, args.residual, psf_size, area_factor=args.factor)
        else:
            DR = model_dynamic_range(args.model, args.residual, psf_size)

        if args.test_normality in ["shapiro", "normaltest"]:
            stats = residual_image_stats(
                args.residual,
                args.test_normality,
                args.data_range,
                args.thresh,
                args.channels,
                args.mask,
            )
        else:
            if not args.test_normality:
                stats = residual_image_stats(
                    args.residual,
                    args.test_normality,
                    args.data_range,
                    args.thresh,
                    args.channels,
                    args.mask,
                )
            else:
                LOGGER.error(f"{R}Please provide correct normality model{W}")
        stats.update(
            {
                model_label: {
                    "DR": DR["global_rms"],
                    "DR_deepest_negative": DR["deepest_negative"],
                    "DR_global_rms": DR["global_rms"],
                    "DR_local_rms": DR["local_rms"],
                }
            }
        )
        output_dict[residual_label] = stats
    elif args.residual and not args.reg:
        if args.residual not in output_dict.keys():
            if args.test_normality in ["shapiro", "normaltest"]:
                stats = residual_image_stats(
                    args.residual,
                    args.test_normality,
                    args.data_range,
                    args.thresh,
                    args.channels,
                    args.mask,
                )
            else:
                if not args.test_normality:
                    stats = residual_image_stats(
                        args.residual,
                        args.test_normality,
                        args.data_range,
                        args.thresh,
                        args.channels,
                        args.mask,
                    )
                else:
                    LOGGER.error(f"{R}Please provide correct normality model{W}")
            output_dict[residual_label] = stats

    if args.restored and args.residual:
        ref_position = _parse_sky_position(args.ref_position)
        kw = {"ref_position": ref_position}
        if args.factor:
            kw["area_factor"] = args.factor
        DR = image_dynamic_range(args.restored, args.residual, **kw)
        LOGGER.info(
            "DR measured at RA={:.6f} DEC={:.6f} (peak {:.4g} Jy/beam){}".format(
                DR["ref_position"][0], DR["ref_position"][1], DR["ref_peak_flux"],
                "" if ref_position else " - this image's own peak; pin "
                "--reference-position to compare images at the same place",
            )
        )
        output_dict[restored_label] = {
            "DR": DR["global_rms"],
            "DR_deepest_negative": DR["deepest_negative"],
            "DR_global_rms": DR["global_rms"],
            "DR_local_rms": DR["local_rms"],
            "DR_ref_position": DR["ref_position"],
            "DR_ref_peak_flux": DR["ref_peak_flux"],
        }
        _warn_on_mismatched_dr_positions(output_dict)

    if args.models:
        models = args.models
        LOGGER.info(f"Number of model pair(s) to compare: {len(models)}")
        if len(models) < 1:
            LOGGER.warn(f"{R}Can only compare two models at a time.{W}")
        else:
            models_list = []
            for i, comp_mod in enumerate(models):
                model1, model2 = comp_mod[0], comp_mod[1]
                models_list.append(
                    [
                        dict(label="{}-model_a_{}".format(args.label, i), path=model1),
                        dict(label="{}-model_b_{}".format(args.label, i), path=model2),
                    ],
                )
            output_dict = compare_models(
                models_list,
                tolerance=args.tolerance,
                off_axis=args.off_axis,
                all_sources=args.all,
                units=args.units,
                shape_limit=args.shape_limit,
                prefix=args.htmlprefix,
                flux_plot=args.fluxplot,
                flux_sigma_shade=args.flux_sigma_shade,
                ftitles=args.ftitles,
                fxlabels=args.fxlabels,
                fylabels=args.fylabels,
                title_size=args.tsize,
                x_label_size=args.xsize,
                y_label_size=args.ysize,
                legend_size=args.legsize,
                xmajor_size=args.xmaj_size,
                ymajor_size=args.ymaj_size,
                bar_size=args.barsize,
                bar_major_size=args.bar_major_size,
                svg=svg,
                restored_image=args.restored,
                model_mappings=compare_model_mappings,
                combined_report=args.combined_report,
                hide_large_flux_errors=args.hide_large_flux_errors,
            )

    if args.noise:
        residuals = args.noise
        LOGGER.info(f"Number of residual pairs to compare: {len(residuals)}")
        if len(residuals) < 1:
            LOGGER.error(f"{R}Can only compare atleast one residual pair.{W}")
        else:
            residuals_list = []
            for i, comp_res in enumerate(residuals):
                res1, res2 = comp_res[0], comp_res[1]
                residuals_list.append(
                    [
                        dict(label="{}-res_a_{}".format(args.label, i), path=res1),
                        dict(label="{}-res_b_{}".format(args.label, i), path=res2),
                    ],
                )
            if args.model:
                output_dict = compare_residuals(
                    residuals_list,
                    args.model,
                    units=args.units,
                    title_size=args.tsize,
                    legend_size=args.legsize,
                    xmajor_size=args.xmaj_size,
                    ymajor_size=args.ymaj_size,
                    x_label_size=args.xsize,
                    y_label_size=args.ysize,
                    area_factor=args.factor,
                    prefix=args.htmlprefix,
                    sort_by=args.sort_sources,
                    svg=args.svg,
                    ref_position=_parse_sky_position(args.ref_position),
                    combined_report=args.combined_report,
                )
            else:
                output_dict = compare_residuals(
                    residuals_list,
                    area_factor=args.factor,
                    fov_factor=args.fov_factor,
                    units=args.units,
                    title_size=args.tsize,
                    xmajor_size=args.xmaj_size,
                    ymajor_size=args.ymaj_size,
                    legend_size=args.legsize,
                    x_label_size=args.xsize,
                    y_label_size=args.ysize,
                    prefix=args.htmlprefix,
                    points=int(args.points) if args.points else 100,
                    sort_by=args.sort_sources,
                    svg=args.svg,
                    ref_position=_parse_sky_position(args.ref_position),
                    combined_report=args.combined_report,
                )

    if args.images:
        configfile = args.config
        if not configfile:
            configfile = "default_sf_config.yml"
            generate_default_config(configfile)
        images = args.images
        sourcery_list = _resolve_compare_source_finders(args.sourcery, len(images))
        images_list = []
        for i, comp_ims in enumerate(images):
            sourcery1 = sourcery_list[2 * i]
            sourcery2 = sourcery_list[2 * i + 1]
            if args.mask:
                image1, image2 = get_image_products(comp_ims, args.mask)
            else:
                image1, image2 = comp_ims[0], comp_ims[1]
            sf_params1 = get_sf_params(configfile)
            sf_params1, _ = apply_sf_cli_overrides(
                sf_params1,
                sourcery=sourcery1,
                restored_image=image1,
                threshold=args.sf_threshold,
                ncpu=args.ncpu,
            )
            out1 = source_finding(sf_params1, sourcery1, mappings=mappings)
            sf_params2 = get_sf_params(configfile)
            sf_params2, _ = apply_sf_cli_overrides(
                sf_params2,
                sourcery=sourcery2,
                restored_image=image2,
                threshold=args.sf_threshold,
                ncpu=args.ncpu,
            )
            out2 = source_finding(sf_params2, sourcery2, mappings=mappings)
            images_list.append(
                [
                    dict(label="{}-model_a_{}".format(args.label, i), path=out1),
                    dict(label="{}-model_b_{}".format(args.label, i), path=out2),
                ]
            )
        output_dict = compare_models(
            images_list,
            tolerance=args.tolerance,
            off_axis=args.off_axis,
            units=args.units,
            shape_limit=args.shape_limit,
            all_sources=args.all,
            prefix=args.htmlprefix,
            flux_plot=args.fluxplot,
            flux_sigma_shade=args.flux_sigma_shade,
            ftitles=args.ftitles,
            fxlabels=args.fxlabels,
            fylabels=args.fylabels,
            title_size=args.tsize,
            x_label_size=args.xsize,
            y_label_size=args.ysize,
            legend_size=args.legsize,
            xmajor_size=args.xmaj_size,
            ymajor_size=args.ymaj_size,
            svg=svg,
            restored_image=args.restored,
            combined_report=args.combined_report,
            hide_large_flux_errors=args.hide_large_flux_errors,
        )

    if args.online:
        models = args.online
        sourcery = args.sourcery[0] if isinstance(args.sourcery, list) else args.sourcery
        threshold = args.thresh
        width = args.width or "5.0d"
        LOGGER.info(f"Using sky width of {width}")
        catalog_prefix = args.catalog_name or "default"
        online_catalog = args.online_catalog
        catalog_name = f"{catalog_prefix}_{online_catalog}_catalog_table.txt"
        images_list = []

        LOGGER.info(f"Extracting phase centre coordinates form {models[0][0]}")
        if models[0][0].endswith(".html"):
            Tigger_model = Tigger.load(models[0][0])
            centre_ra_deg, centre_dec_deg = _get_phase_centre(Tigger_model)
            centre_coord = deg2ra(centre_ra_deg) + "," + deg2dec(centre_dec_deg)
            centre_coord = centre_coord.split(",")
        elif models[0][0].endswith(".fits"):
            centre_ra_deg, centre_dec_deg = fitsInfo(models[0][0])["centre"]
            centre_coord = deg2ra(centre_ra_deg) + "," + deg2dec(centre_dec_deg)
            centre_coord = centre_coord.split(",")
        else:
            if args.centre_coord:
                centre_coord = args.centre_coord.split(",")
            else:
                LOGGER.error("Please supply central coordinates using -ptc. See --help")

        LOGGER.info(f"Quering the {online_catalog} catalog with width of {width} at {centre_coord}")
        table = get_online_catalog(
            catalog=online_catalog.upper(),
            centre_coord=centre_coord,
            width="5.0d",
            thresh=threshold,
            catalog_table=catalog_name,
        )

        if table:
            for i, ims in enumerate(models):
                image1 = ims[0]
                if image1.endswith(".fits"):
                    configfile = "default_sf_config.yml"
                    generate_default_config(configfile)
                    sf_params1 = get_sf_params(configfile)
                    sf_params1[sourcery]["filename"] = image1
                    out1 = source_finding(sf_params1, sourcery, mappings=mappings)
                    image1 = out1

                images_list.append(
                    [
                        dict(label="{}-model_a_{}".format(args.label, i), path=image1),
                        dict(label="{}-model_b_{}".format(args.label, i), path=catalog_name),
                    ]
                )

            output_dict = compare_models(
                images_list,
                tolerance=args.tolerance,
                shape_limit=args.shape_limit,
                off_axis=args.off_axis,
                all_sources=args.all,
                units=args.units,
                prefix=args.htmlprefix,
                flux_plot=args.fluxplot,
                flux_sigma_shade=args.flux_sigma_shade,
                restored_image=args.restored,
                ftitles=args.ftitles,
                fxlabels=args.fxlabels,
                fylabels=args.fylabels,
                title_size=args.tsize,
                x_label_size=args.xsize,
                y_label_size=args.ysize,
                legend_size=args.legsize,
                xmajor_size=args.xmaj_size,
                ymajor_size=args.ymaj_size,
                svg=svg,
                model_mappings=compare_model_mappings,
                combined_report=args.combined_report,
                hide_large_flux_errors=args.hide_large_flux_errors,
            )
        else:
            LOGGER.warn(f"No object found around (ICRS) position {centre_coord}")

    if args.subimage_noise:
        centre_coords = []
        output_dict = {}
        sizes = []
        if args.centre_pix_size:
            for cps in args.centre_pix_size[0]:
                centre_pix = (int(cps.split(",")[0]), int(cps.split(",")[1]))
                centre_coords.append(centre_pix)
                sizes.append(int(cps.split(",")[-1]))
            output_dict = plot_subimage_stats(
                args.subimage_noise[0],
                centre_coords,
                sizes,
                units=args.units,
                svg=args.svg,
                title_size=args.tsize,
                x_label_size=args.xsize,
                y_label_size=args.ysize,
                bar_label_size=args.barsize,
                htmlprefix=(args.htmlprefix if args.htmlprefix else "default"),
            )
        else:
            LOGGER.error(f"{R}Provide Centre coordinates in pixels and size of subimage(s).{W}")

    if args.reg:
        centre_coords = []
        stats = get_region_stats(args.residual, args.reg)
        output_dict[residual_label] = stats

    if output_dict:
        if args.outfile:
            json_dump(output_dict, filename=args.outfile)
        else:
            json_dump(output_dict)
