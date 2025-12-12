import scipy.ndimage
from scipy import ndimage

import rtree
import numpy as np
import pandas as pd
from scipy.spatial import distance
import itertools
import math
import matplotlib.pyplot as plt
import matplotlib.path as mpath
import cv2

import copy

from datetime import datetime


def line(p1, p2):
    A = (p1[1] - p2[1])
    B = (p2[0] - p1[0])
    C = (p1[0] * p2[1] - p2[0] * p1[1])
    return A, B, -C


def intersection(L1, L2):  # cramer rule
    D = L1[0] * L2[1] - L1[1] * L2[0]
    Dx = L1[2] * L2[1] - L1[1] * L2[2]
    Dy = L1[0] * L2[2] - L1[2] * L2[0]
    if D != 0:
        x = Dx / D
        y = Dy / D
        return x, y
    else:
        return False


def drawLineColored(X, C):
    for i in range(X.shape[0] - 1):
        plt.plot(X[i:i + 2, 0], X[i:i + 2, 1], c=C[i, :])


def dist(p, q):
    "Return the Euclidean distance between points p and q."
    return math.hypot(p[0] - q[0], p[1] - q[1])


def sparse_subset_gaus(points, r, w, sub=20):
    result = []
    index = rtree.index.Index()
    for i, p in enumerate(points):
        px, py = p
        windowy_p = 10
        windowx_p = 10
        windowy_n = 10
        windowx_n = 10
        if py - windowy_n <= 0:
            windowy_n = windowy_n - np.abs(windowy_n - py)
        if px - windowx_n <= 0:
            windowx_n = windowx_n - np.abs(windowx_n - px)

        if py + windowy_p >= 180:
            windowy_p = windowy_p - ((py + windowy_p) - 180)
        if px + windowx_p >= 600:
            windowx_p = windowx_p - ((px + windowx_p) - 600)

        weight = 1 - np.mean(w[py - windowy_n:py + windowy_p, px - windowx_n:px + windowx_p])
        rr = r + np.maximum(np.round(sub * weight), 1.).astype(np.int8)
        nearby = index.intersection((px - rr, py - rr, px + rr, py + rr))
        if all(dist(p, points[j]) >= rr for j in nearby):
            result.append(p)
            index.insert(i, (px, py, px, py))
    return result


def sparse_subset_uni(points, r):
    result = []
    index = rtree.index.Index()
    for i, p in enumerate(points):
        px, py = p
        nearby = index.intersection((px - r, py - r, px + r, py + r))

        if all(dist(p, points[j]) >= r for j in nearby):
            result.append(p)
            index.insert(i, (px, py, px, py))

    return result


def simplex_conditions(row, columns, n):
    for col in columns:
        if type(col) == int and col < n:
            if row[col] == row[col + 1]:
                return False

        elif type(col) == tuple:
            if row[col[1]] != row[col]:
                return False
    else:
        return True


def create_n_simplexes(one_spxs, n):
    df = one_spxs
    for combo in list(itertools.combinations(range(n + 1), 2))[1:]:
        try:
            if combo[0] == 0:
                df = pd.merge(left=df, right=one_spxs.rename(columns={1: combo[1]}), on=0,
                              how='left').dropna().astype(int)
            else:
                df = pd.merge(
                    left=df,
                    right=one_spxs.rename(columns={0: combo[0], 1: combo}),
                    on=combo[0],
                    how='left'
                ).dropna().drop_duplicates().astype(int)
        except:
            continue
    cols = df.columns

    n_simplexes = []
    if len(df) > 0:
        n_simplexes = [tuple(simplex)
                       for simplex in df[df.apply(lambda x: simplex_conditions(x, cols, n), axis=1)][[col
                                                                                                      for col in
                                                                                                      df.columns if
                                                                                                      type(
                                                                                                          col) == int]].values]

    return n_simplexes


def plot_two_simplexes_counting(angle_thresh, point_cloud, distance_matrix, epsilon, one_simplexes_color='#6DA5BA',
                                two_simplexes_color='#E0513B'):
    scanline = []
    one_simplicies = [(x, y) for (x, y) in zip(*np.where(distance_matrix <= epsilon)) if x < y]
    two_simplicies = create_n_simplexes(one_spxs=pd.DataFrame(one_simplicies), n=2)

    # pd.DataFrame(point_cloud).rename(columns={0: 'x', 1: 'y'}).plot(
    #     kind='scatter',
    #     x='x',
    #     y='y',
    #     s=7,
    #     c=one_simplexes_color
    # )
    binary_count = np.zeros((180, 600))
    for two_simplex in two_simplicies:
        # Path = mpath.Path

        x1, y1 = point_cloud[two_simplex[0]]
        x2, y2 = point_cloud[two_simplex[1]]
        x3, y3 = point_cloud[two_simplex[2]]

        def lengthSquare(X, Y):
            xDiff = X[0] - Y[0]
            yDiff = X[1] - Y[1]
            return xDiff * xDiff + yDiff * yDiff

        A = (x1, y1)
        B = (x2, y2)
        C = (x3, y3)

        a2 = lengthSquare(B, C)
        b2 = lengthSquare(A, C)
        c2 = lengthSquare(A, B)

        # length of sides be a, b, c
        a = math.sqrt(a2)
        b = math.sqrt(b2)
        c = math.sqrt(c2)

        # From Cosine law
        alpha = math.acos((b2 + c2 - a2) /
                          (2 * b * c + 1e-9))
        betta = math.acos((a2 + c2 - b2) /
                          (2 * a * c + 1e-9))
        gamma = math.acos((a2 + b2 - c2) /
                          (2 * a * b + 1e-9))

        # Converting to degree
        alpha = alpha * 180 / math.pi
        betta = betta * 180 / math.pi
        gamma = gamma * 180 / math.pi

        min_angle = np.min(np.array([alpha, betta, gamma]))
        if min_angle >= angle_thresh:
            continue
        xx, yy = insidetriangle(x1, x2, x3, y1, y2, y3)
        for id, x in enumerate(xx):
            y = int(yy[id])
            x = int(x)
            binary_count[y, x] += 1
        xx = np.unique(xx)
        scanline.append(xx)
    return scanline, binary_count


def insidetriangle(x1, x2, x3, y1, y2, y3):
    xs = np.array((x1, x2, x3), dtype=float)
    ys = np.array((y1, y2, y3), dtype=float)
    x_range = np.arange(np.min(xs), np.max(xs) + 1)
    y_range = np.arange(np.min(ys), np.max(ys) + 1)
    X, Y = np.meshgrid(x_range, y_range)
    xc = np.mean(xs)
    yc = np.mean(ys)
    triangle = np.ones(X.shape, dtype=bool)
    for i in range(3):
        ii = (i + 1) % 3
        if xs[i] == xs[ii]:
            include = X * (xc - xs[i]) / abs(xc - xs[i]) > xs[i] * (xc - xs[i]) / abs(xc - xs[i])
        else:
            poly = np.poly1d([(ys[ii] - ys[i]) / (xs[ii] - xs[i]), ys[i] - xs[i] * (ys[ii] - ys[i]) / (xs[ii] - xs[i])])
            include = Y * (yc - poly(xc)) / abs(yc - poly(xc)) > poly(X) * (yc - poly(xc)) / abs(yc - poly(xc))
        triangle *= include
    return X[triangle], Y[triangle]


def vic(x, linear_us_gt_thresh, img):
    x = ((x * 1.)).astype(np.float64)
    x = x.tolist()
    if len(x) >= 2:
        dm_x = distance.cdist(x, x, metric='euclidean')  # 'euclidean')
        dm = dm_x
        pc = x
        angle_thresh = 120
        scanline, binary_count = plot_two_simplexes_counting(angle_thresh, point_cloud=pc, distance_matrix=dm,
                                                             epsilon=60.,
                                                             one_simplexes_color='#000000',
                                                             two_simplexes_color='#adab07')  # 60
    else:

        scanline = [[10000], [1000000]]
        binary_count = [0]
    return scanline, binary_count


def spec_image_proc(img, ground_truth):
    """
    example file
    """
    file = 'type_a'
    if file == 'type_a':
        x_lh = 120
        x_rh = 1992
        trapez_top_y = 37
        trapez_bottom_y = 996
        img = img[trapez_top_y:trapez_bottom_y, x_lh:x_rh]
        ground_truth = ground_truth[trapez_top_y:trapez_bottom_y, x_lh:x_rh]
        img = cv2.resize(img, (601, 256))
        ground_truth = cv2.resize(ground_truth, (601, 256), interpolation=cv2.INTER_AREA)
        # these are after the cropped to acquire the straight lines
        lhs_top = [240, 0]
        rhs_top = [361, 0]
        # these are only if the trapezoid reaches the max image width
        rhs_bottom = [601, 256]
        lhs_bottom = [0, 256]
    return img, ground_truth, lhs_top, rhs_top, rhs_bottom, lhs_bottom


def main(loc, loc_gt):
    img = cv2.imread(loc, cv2.IMREAD_GRAYSCALE)
    img_og = copy.copy(img)
    ground_truth = cv2.imread(loc_gt, cv2.IMREAD_GRAYSCALE)
    gt_og = copy.copy(ground_truth)

    img, ground_truth, lhs_top, rhs_top, rhs_bottom, lhs_bottom = spec_image_proc(img, ground_truth)
    ground_truth = (ground_truth > 0) * 1.

    start_time = datetime.now()

    start_time_lin = datetime.now()

    y = np.linspace(0, 256, 300)
    if rhs_top[0] == -1:
        linear_us = np.array(img)
        linear_us_gt = np.abs(np.array(ground_truth))
    else:
        L1 = line(rhs_bottom, rhs_top)
        L2 = line(lhs_bottom, lhs_top)
        R = intersection(L1, L2)
        scanlines_cv = []
        scanlines_gt = []
        entry_point = []
        for iii in range(600):
            x1 = iii
            scanline = line(R, [x1, 256])
            x0 = int(round(scanline[2] / scanline[0]))
            entry_point.append(x0)
            x = np.linspace(x0, x1, 300)
            zi_cv = cv2.remap(img, np.float32(x), np.float32(y), cv2.INTER_LINEAR)
            scanlines_cv.append(zi_cv)
        linear_us_cv = np.array(scanlines_cv).T
        linear_us_cv = linear_us_cv[0]
        linear_us = linear_us_cv

        end_time_lin = datetime.now()
        print('Duration linearisation: {}'.format(end_time_lin - start_time_lin))

        for iii in range(600):
            x1, y1 = iii, 256
            scanline = line(R, [x1, y1])
            x0 = int(round(scanline[2] / scanline[0]))
            entry_point.append(x0)
            x, y = np.linspace(x0, x1, 300), np.linspace(0, y1, 300)
            zi_gt = scipy.ndimage.map_coordinates(ground_truth.T, np.vstack((x, y)))
            scanlines_gt.append(zi_gt)
        linear_us_gt = np.abs(np.array(scanlines_gt).T)

    threshold_gt = np.sum(linear_us_gt, 0) > 0.5
    linear_us_gt_thresh = np.tile(np.expand_dims(threshold_gt, 0), (300, 1))
    med_set = []
    start_time_med = datetime.now()
    medfilt_vert = linear_us
    for xx in range(6):  # 6
        med_set.append(medfilt_vert)
        medfilt_vert = ndimage.gaussian_filter(medfilt_vert, sigma=[1.8, 0.2])  # [1.8,0.2]
    std = np.std(med_set, axis=0)

    end_time_med = datetime.now()
    print('Duration median: {}'.format(end_time_med - start_time_med))

    std = ndimage.gaussian_filter(std, 1.0)

    def distance(point1, point2):
        return math.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)

    def idealFilterLP(D0, imgShape):
        base = np.zeros(imgShape[:2])
        rows, cols = imgShape[:2]
        center = (rows / 2, cols / 2)
        for x in range(cols):
            for y in range(rows):
                if distance((y, x), center) < D0:
                    base[y, x] = 1
        return base

    start_time_pc_gen = datetime.now()

    std = std[100:-20, :]
    img = std
    original = np.fft.fft2(img)
    center = np.fft.fftshift(original)
    LowPassCenter = center * idealFilterLP(140, img.shape)  # 140=14035
    LowPass = np.fft.ifftshift(LowPassCenter)
    inverse_LowPass = np.abs(np.fft.ifft2(LowPass))

    thresh_inverse_LowPass = inverse_LowPass > 4.  # 4
    thresh_inverse_LowPass = thresh_inverse_LowPass.T
    x = np.argwhere(thresh_inverse_LowPass)

    end_time_pc_gen = datetime.now()
    print('Duration pc gen: {}'.format(end_time_pc_gen - start_time_pc_gen))

    def grid_density_gaussian_filter(x0, y0, x1, y1, w, h, data):
        kx = (w - 1) / (x1 - x0)
        ky = (h - 1) / (y1 - y0)
        rh = 20
        rw = 20
        borderw = rw
        borderh = rh
        imgw = (w + 2 * borderw)
        imgh = (h + 2 * borderh)
        img = np.zeros((imgh, imgw))
        for x, y in data:
            ix = int((x - x0) * kx) + borderw
            iy = int((y - y0) * ky) + borderh
            if 0 <= ix < imgw and 0 <= iy < imgh:
                img[iy][ix] += 1
        return ndimage.gaussian_filter(img, (rh, rw))  ## gaussian convolution

    start_time_pc_sparse = datetime.now()

    x = sparse_subset_uni(x, 1)
    end_time_pc_sparse = datetime.now()
    print('Duration pc sparse: {}'.format(end_time_pc_sparse - start_time_pc_sparse))

    x = np.array(x)
    view_xmin = 0
    view_ymin = 0
    view_xmax = 600
    view_ymax = 180

    if len(x) == 0:
        results = [1.] * 600
        return img_og, gt_og, results

    xl = x[:, 0]
    yl = x[:, 1]
    xlvis = []
    ylvis = []
    for i in range(0, len(xl)):
        if view_xmin < xl[i] < view_xmax and view_ymin < yl[i] < view_ymax:
            xlvis.append(xl[i])
            ylvis.append(yl[i])

    zd = grid_density_gaussian_filter(view_xmin, view_ymin, view_xmax, view_ymax, 601, 181, zip(xl, yl))
    zd = zd ** 2
    zd = zd / np.max(zd)
    x = sparse_subset_gaus(x, 15, zd)

    end_time_pc_sparse = datetime.now()
    print('Duration pc sparse: {}'.format(end_time_pc_sparse - start_time_pc_sparse))

    start_time_complex = datetime.now()

    x = np.array(x)
    scanline, binary_count = vic(np.array(x), linear_us_gt_thresh, linear_us)

    end_time_complex = datetime.now()
    print('Duration complex: {}'.format(end_time_complex - start_time_complex))

    scanline = [item for sublist in scanline for item in sublist]
    scanline_sum = []
    for id in range(600):
        scanline_sum.append(scanline.count(float(id)))
    scanline_sum = np.array(scanline_sum)
    if np.sum(np.array(binary_count)) >= 800000:
        print('1')
        scanline_sum = scanline_sum <= 3.  # 1.
    else:
        print('2')
        scanline_sum = scanline_sum <= 1.  # 1.

    results = scanline_sum

    end_time = datetime.now()
    print('Duration: {}'.format(end_time - start_time))
    print('END')
    return img_og, gt_og, results


if __name__ == "__main__":
    """
    results are linearised
    1 = artefact line
    """
    loc = '/home/cyb3/repos/artefact-detection-py/3_02_img.png'
    loc_gt = '/home/cyb3/repos/artefact-detection-py/3_02_gt.png'
    img, gt, scanline_eval = main(loc, loc_gt)
    plt.subplot(3, 1, 1)
    plt.imshow(img)
    plt.subplot(3, 1, 2)
    plt.imshow(gt)
    plt.subplot(3, 1, 3)
    plt.plot(np.array(scanline_eval))
    plt.show()
