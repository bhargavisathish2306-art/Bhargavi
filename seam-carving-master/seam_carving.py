import numpy as np
import cv2
import numba

# --------------------------------------------------------------------------
# Numba-Accelerated Core DP & Array Manipulation Kernel Routines
# --------------------------------------------------------------------------

@numba.njit(fastmath=True)
def numba_cumulative_map_backward(energy_map):
    m, n = energy_map.shape
    cum = energy_map.copy()
    for row in range(1, m):
        for col in range(n):
            c_min = col - 1 if col > 0 else 0
            c_max = col + 2 if col + 2 <= n else n
            cum[row, col] += np.min(cum[row - 1, c_min:c_max])
    return cum

@numba.njit(fastmath=True)
def numba_cumulative_map_forward(energy_map, matrix_x, matrix_y_left, matrix_y_right):
    m, n = energy_map.shape
    output = energy_map.copy()
    for row in range(1, m):
        for col in range(n):
            if col == 0:
                e_right = output[row - 1, col + 1] + matrix_x[row - 1, col + 1] + matrix_y_right[row - 1, col + 1]
                e_up = output[row - 1, col] + matrix_x[row - 1, col]
                output[row, col] += min(e_right, e_up)
            elif col == n - 1:
                e_left = output[row - 1, col - 1] + matrix_x[row - 1, col - 1] + matrix_y_left[row - 1, col - 1]
                e_up = output[row - 1, col] + matrix_x[row - 1, col]
                output[row, col] += min(e_left, e_up)
            else:
                e_left = output[row - 1, col - 1] + matrix_x[row - 1, col - 1] + matrix_y_left[row - 1, col - 1]
                e_right = output[row - 1, col + 1] + matrix_x[row - 1, col + 1] + matrix_y_right[row - 1, col + 1]
                e_up = output[row - 1, col] + matrix_x[row - 1, col]
                output[row, col] += min(e_left, e_right, e_up)
    return output

@numba.njit(fastmath=True)
def numba_find_seam(cumulative_map):
    m, n = cumulative_map.shape
    seam = np.zeros(m, dtype=np.int32)
    seam[-1] = np.argmin(cumulative_map[-1])
    for row in range(m - 2, -1, -1):
        prev_x = seam[row + 1]
        c_min = prev_x - 1 if prev_x > 0 else 0
        c_max = prev_x + 2 if prev_x + 2 <= n else n
        seam[row] = c_min + np.argmin(cumulative_map[row, c_min:c_max])
    return seam

@numba.njit(fastmath=True)
def numba_delete_seam(image, seam):
    m, n, ch = image.shape
    output = np.zeros((m, n - 1, ch), dtype=image.dtype)
    for row in range(m):
        col = seam[row]
        output[row, :col, :] = image[row, :col, :]
        output[row, col:, :] = image[row, col + 1:, :]
    return output

@numba.njit(fastmath=True)
def numba_delete_seam_mask(mask, seam):
    m, n = mask.shape
    output = np.zeros((m, n - 1), dtype=mask.dtype)
    for row in range(m):
        col = seam[row]
        output[row, :col] = mask[row, :col]
        output[row, col:] = mask[row, col + 1:]
    return output

@numba.njit(fastmath=True)
def numba_add_seam(image, seam):
    m, n, ch = image.shape
    output = np.zeros((m, n + 1, ch), dtype=image.dtype)
    for row in range(m):
        col = seam[row]
        for c in range(ch):
            if col == 0:
                p = (image[row, 0, c] + image[row, 1, c]) / 2.0
                output[row, 0, c] = image[row, 0, c]
                output[row, 1, c] = p
                output[row, 2:, c] = image[row, 1:, c]
            else:
                p = (image[row, col - 1, c] + image[row, col, c]) / 2.0
                output[row, :col, c] = image[row, :col, c]
                output[row, col, c] = p
                output[row, col + 1:, c] = image[row, col:, c]
    return output

@numba.njit(fastmath=True)
def numba_add_seam_mask(mask, seam):
    m, n = mask.shape
    output = np.zeros((m, n + 1), dtype=mask.dtype)
    for row in range(m):
        col = seam[row]
        if col == 0:
            p = (mask[row, 0] + mask[row, 1]) / 2.0
            output[row, 0] = mask[row, 0]
            output[row, 1] = p
            output[row, 2:] = mask[row, 1:]
        else:
            p = (mask[row, col - 1] + mask[row, col]) / 2.0
            output[row, :col] = mask[row, :col]
            output[row, col] = p
            output[row, col + 1:] = mask[row, col:]
    return output

# Warm up Numba JIT compiler on startup so the first request is instant!
def _warmup_numba():
    dummy_img = np.zeros((10, 10, 3), dtype=np.float64)
    dummy_mask = np.zeros((10, 10), dtype=np.float64)
    dummy_energy = np.zeros((10, 10), dtype=np.float64)
    dummy_seam = np.zeros(10, dtype=np.int32)
    
    numba_cumulative_map_backward(dummy_energy)
    numba_cumulative_map_forward(dummy_energy, dummy_energy, dummy_energy, dummy_energy)
    numba_find_seam(dummy_energy)
    numba_delete_seam(dummy_img, dummy_seam)
    numba_delete_seam_mask(dummy_mask, dummy_seam)
    numba_add_seam(dummy_img, dummy_seam)
    numba_add_seam_mask(dummy_mask, dummy_seam)

_warmup_numba()


class SeamCarver:
    def __init__(self, filename, out_height, out_width, protect_mask='', object_mask=''):
        self.filename = filename
        self.out_height = out_height
        self.out_width = out_width

        self.in_image = cv2.imread(filename).astype(np.float64)
        self.in_height, self.in_width = self.in_image.shape[:2]
        self.out_image = np.copy(self.in_image)

        self.object = (object_mask != '')
        if self.object:
            self.mask = cv2.imread(object_mask, 0).astype(np.float64)
            self.protect = False
        else:
            self.protect = (protect_mask != '')
            if self.protect:
                self.mask = cv2.imread(protect_mask, 0).astype(np.float64)

        self.kernel_x = np.array([[0., 0., 0.], [-1., 0., 1.], [0., 0., 0.]], dtype=np.float64)
        self.kernel_y_left = np.array([[0., 0., 0.], [0., 0., 1.], [0., -1., 0.]], dtype=np.float64)
        self.kernel_y_right = np.array([[0., 0., 0.], [1., 0., 0.], [0., -1., 0.]], dtype=np.float64)

        self.constant = 1000.0
        self.start()

    def start(self):
        if self.object:
            self.object_removal()
        else:
            self.seams_carving()

    def seams_carving(self):
        delta_row = int(self.out_height - self.in_height)
        delta_col = int(self.out_width - self.in_width)

        if delta_col < 0:
            self.seams_removal(abs(delta_col))
        elif delta_col > 0:
            self.seams_insertion(delta_col)

        if delta_row < 0:
            self.out_image = self.rotate_image(self.out_image, 1)
            if self.protect:
                self.mask = self.rotate_mask(self.mask, 1)
            self.seams_removal(abs(delta_row))
            self.out_image = self.rotate_image(self.out_image, 0)
        elif delta_row > 0:
            self.out_image = self.rotate_image(self.out_image, 1)
            if self.protect:
                self.mask = self.rotate_mask(self.mask, 1)
            self.seams_insertion(delta_row)
            self.out_image = self.rotate_image(self.out_image, 0)

    def object_removal(self):
        rotate = False
        object_height, object_width = self.get_object_dimension()
        if object_height < object_width:
            self.out_image = self.rotate_image(self.out_image, 1)
            self.mask = self.rotate_mask(self.mask, 1)
            rotate = True

        while len(np.where(self.mask[:, :] > 0)[0]) > 0:
            energy_map = self.calc_energy_map()
            energy_map[np.where(self.mask[:, :] > 0)] *= -self.constant
            cumulative_map = self.cumulative_map_forward(energy_map)
            seam_idx = self.find_seam(cumulative_map)
            self.delete_seam(seam_idx)
            self.delete_seam_on_mask(seam_idx)

        if not rotate:
            num_pixels = self.in_width - self.out_image.shape[1]
        else:
            num_pixels = self.in_height - self.out_image.shape[1]

        if num_pixels > 0:
            self.seams_insertion(num_pixels)
        if rotate:
            self.out_image = self.rotate_image(self.out_image, 0)

    def seams_removal(self, num_pixel):
        if self.protect:
            for _ in range(num_pixel):
                energy_map = self.calc_energy_map()
                energy_map[np.where(self.mask > 0)] *= self.constant
                cumulative_map = self.cumulative_map_forward(energy_map)
                seam_idx = self.find_seam(cumulative_map)
                self.delete_seam(seam_idx)
                self.delete_seam_on_mask(seam_idx)
        else:
            for _ in range(num_pixel):
                energy_map = self.calc_energy_map()
                cumulative_map = self.cumulative_map_forward(energy_map)
                seam_idx = self.find_seam(cumulative_map)
                self.delete_seam(seam_idx)

    def seams_insertion(self, num_pixel):
        if self.protect:
            temp_image = np.copy(self.out_image)
            temp_mask = np.copy(self.mask)
            seams_record = []

            for _ in range(num_pixel):
                energy_map = self.calc_energy_map()
                energy_map[np.where(self.mask[:, :] > 0)] *= self.constant
                cumulative_map = self.cumulative_map_backward(energy_map)
                seam_idx = self.find_seam(cumulative_map)
                seams_record.append(seam_idx)
                self.delete_seam(seam_idx)
                self.delete_seam_on_mask(seam_idx)

            self.out_image = np.copy(temp_image)
            self.mask = np.copy(temp_mask)
            for _ in range(len(seams_record)):
                seam = seams_record.pop(0)
                self.add_seam(seam)
                self.add_seam_on_mask(seam)
                seams_record = self.update_seams(seams_record, seam)
        else:
            temp_image = np.copy(self.out_image)
            seams_record = []

            for _ in range(num_pixel):
                energy_map = self.calc_energy_map()
                cumulative_map = self.cumulative_map_backward(energy_map)
                seam_idx = self.find_seam(cumulative_map)
                seams_record.append(seam_idx)
                self.delete_seam(seam_idx)

            self.out_image = np.copy(temp_image)
            for _ in range(len(seams_record)):
                seam = seams_record.pop(0)
                self.add_seam(seam)
                seams_record = self.update_seams(seams_record, seam)

    def calc_energy_map(self):
        b, g, r = cv2.split(self.out_image)
        b_energy = np.absolute(cv2.Scharr(b, -1, 1, 0)) + np.absolute(cv2.Scharr(b, -1, 0, 1))
        g_energy = np.absolute(cv2.Scharr(g, -1, 1, 0)) + np.absolute(cv2.Scharr(g, -1, 0, 1))
        r_energy = np.absolute(cv2.Scharr(r, -1, 1, 0)) + np.absolute(cv2.Scharr(r, -1, 0, 1))
        return b_energy + g_energy + r_energy

    def cumulative_map_backward(self, energy_map):
        return numba_cumulative_map_backward(energy_map)

    def cumulative_map_forward(self, energy_map):
        matrix_x = self.calc_neighbor_matrix(self.kernel_x)
        matrix_y_left = self.calc_neighbor_matrix(self.kernel_y_left)
        matrix_y_right = self.calc_neighbor_matrix(self.kernel_y_right)
        return numba_cumulative_map_forward(energy_map, matrix_x, matrix_y_left, matrix_y_right)

    def calc_neighbor_matrix(self, kernel):
        b, g, r = cv2.split(self.out_image)
        return (np.absolute(cv2.filter2D(b, -1, kernel=kernel)) +
                np.absolute(cv2.filter2D(g, -1, kernel=kernel)) +
                np.absolute(cv2.filter2D(r, -1, kernel=kernel)))

    def find_seam(self, cumulative_map):
        return numba_find_seam(cumulative_map)

    def delete_seam(self, seam_idx):
        self.out_image = numba_delete_seam(self.out_image, seam_idx)

    def delete_seam_on_mask(self, seam_idx):
        self.mask = numba_delete_seam_mask(self.mask, seam_idx)

    def add_seam(self, seam_idx):
        self.out_image = numba_add_seam(self.out_image, seam_idx)

    def add_seam_on_mask(self, seam_idx):
        self.mask = numba_add_seam_mask(self.mask, seam_idx)

    def update_seams(self, remaining_seams, current_seam):
        output = []
        for seam in remaining_seams:
            seam[np.where(seam >= current_seam)] += 2
            output.append(seam)
        return output

    def rotate_image(self, image, ccw):
        if ccw:
            return np.rot90(image, 1)
        else:
            return np.rot90(image, -1)

    def rotate_mask(self, mask, ccw):
        if ccw:
            return np.rot90(mask, 1)
        else:
            return np.rot90(mask, -1)

    def get_object_dimension(self):
        rows, cols = np.where(self.mask > 0)
        if len(rows) == 0 or len(cols) == 0:
            return 0, 0
        height = np.amax(rows) - np.amin(rows) + 1
        width = np.amax(cols) - np.amin(cols) + 1
        return height, width

    def save_result(self, filename):
        cv2.imwrite(filename, self.out_image.astype(np.uint8))
