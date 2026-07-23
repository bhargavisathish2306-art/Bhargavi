import os
import io
import time
import base64
import numpy as np
import cv2
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory
from seam_carving import (
    SeamCarver, 
    numba_cumulative_map_backward, 
    numba_find_seam
)

app = Flask(__name__, static_folder='static', static_url_path='')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXAMPLE_DIR = os.path.join(BASE_DIR, 'example')
IN_DIR = os.path.join(BASE_DIR, 'in', 'images')
TEMP_DIR = os.path.join(BASE_DIR, 'temp')
os.makedirs(TEMP_DIR, exist_ok=True)

def base64_to_cv2(b64_str):
    if ',' in b64_str:
        b64_str = b64_str.split(',')[1]
    img_bytes = base64.b64decode(b64_str)
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    return cv2.imdecode(img_array, cv2.IMREAD_COLOR)

def cv2_to_base64(cv2_img, format='.png'):
    _, buffer = cv2.imencode(format, cv2_img)
    b64_bytes = base64.b64encode(buffer)
    return 'data:image/png;base64,' + b64_bytes.decode('utf-8')

def generate_energy_heatmap(img_cv2, mask_cv2=None, is_object=False, is_protect=False):
    b, g, r = cv2.split(img_cv2.astype(np.float64))
    b_energy = np.absolute(cv2.Scharr(b, -1, 1, 0)) + np.absolute(cv2.Scharr(b, -1, 0, 1))
    g_energy = np.absolute(cv2.Scharr(g, -1, 1, 0)) + np.absolute(cv2.Scharr(g, -1, 0, 1))
    r_energy = np.absolute(cv2.Scharr(r, -1, 1, 0)) + np.absolute(cv2.Scharr(r, -1, 0, 1))
    energy = b_energy + g_energy + r_energy

    if mask_cv2 is not None and mask_cv2.size > 0:
        gray_mask = cv2.cvtColor(mask_cv2, cv2.COLOR_BGR2GRAY) if len(mask_cv2.shape) == 3 else mask_cv2
        if is_object:
            energy[gray_mask > 30] = 0
        elif is_protect:
            energy[gray_mask > 30] *= 10.0

    energy_norm = cv2.normalize(energy, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heatmap = cv2.applyColorMap(energy_norm, cv2.COLORMAP_TURBO)
    return cv2_to_base64(heatmap)

def find_seams_visualization(img_cv2, num_seams=8):
    vis = img_cv2.copy()
    h, w, _ = img_cv2.shape
    
    b, g, r = cv2.split(vis.astype(np.float64))
    energy = (np.absolute(cv2.Scharr(b, -1, 1, 0)) + np.absolute(cv2.Scharr(b, -1, 0, 1)) +
              np.absolute(cv2.Scharr(g, -1, 1, 0)) + np.absolute(cv2.Scharr(g, -1, 0, 1)) +
              np.absolute(cv2.Scharr(r, -1, 1, 0)) + np.absolute(cv2.Scharr(r, -1, 0, 1)))

    curr_energy = energy.copy()
    
    for k in range(min(num_seams, max(1, w // 10))):
        cum_map = numba_cumulative_map_backward(curr_energy)
        seam = numba_find_seam(cum_map)
        
        color = (255, 255, 0) if k % 2 == 0 else (255, 0, 255)
        for r_idx, c_idx in enumerate(seam):
            cv2.circle(vis, (c_idx, r_idx), 1, color, -1)
            curr_energy[r_idx, max(0, c_idx-2):min(w, c_idx+3)] += 1e5

    return cv2_to_base64(vis)

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/api/presets', methods=['GET'])
def get_presets():
    presets = []
    preset_files = [
        ('image6.jpg', 'Coastal Beach Landscape', 'Ideal for content-aware width reduction'),
        ('image.jpg', 'Bench & Trees', 'Great for object removal and retargeting'),
        ('image17_result.png', 'Architecture', 'Great for seam expansion & scaling')
    ]
    
    for filename, name, desc in preset_files:
        path = os.path.join(EXAMPLE_DIR, filename)
        if not os.path.exists(path):
            path = os.path.join(IN_DIR, filename)
        if os.path.exists(path):
            img = cv2.imread(path)
            h, w = img.shape[:2]
            presets.append({
                'id': filename,
                'name': name,
                'description': desc,
                'dimensions': f'{w}x{h}',
                'image': cv2_to_base64(img)
            })
    return jsonify(presets)

@app.route('/api/energy', methods=['POST'])
def get_energy():
    data = request.json
    if not data or 'image' not in data:
        return jsonify({'error': 'Missing image parameter'}), 400
    
    img = base64_to_cv2(data['image'])
    mask = base64_to_cv2(data['mask']) if 'mask' in data and data['mask'] else None
    is_object = data.get('is_object', False)
    is_protect = data.get('is_protect', False)
    
    heatmap_b64 = generate_energy_heatmap(img, mask, is_object, is_protect)
    seam_b64 = find_seams_visualization(img)
    return jsonify({
        'energy_map': heatmap_b64,
        'seam_overlay': seam_b64,
        'width': img.shape[1],
        'height': img.shape[0]
    })

@app.route('/api/process', methods=['POST'])
def process_seam_carving():
    start_time = time.time()
    data = request.json
    if not data or 'image' not in data:
        return jsonify({'error': 'Missing image parameter'}), 400

    image_b64 = data['image']
    mode = data.get('mode', 'resize')
    target_width = int(data.get('target_width', 0))
    target_height = int(data.get('target_height', 0))
    mask_b64 = data.get('mask', None)

    temp_img_path = os.path.join(TEMP_DIR, f'input_{int(time.time()*1000)}.png')
    temp_out_path = os.path.join(TEMP_DIR, f'output_{int(time.time()*1000)}.png')
    temp_mask_path = os.path.join(TEMP_DIR, f'mask_{int(time.time()*1000)}.png') if mask_b64 else ''

    img_cv2 = base64_to_cv2(image_b64)
    in_h, in_w = img_cv2.shape[:2]
    
    MAX_DIM = 900
    if max(in_h, in_w) > MAX_DIM:
        scale = MAX_DIM / float(max(in_h, in_w))
        work_w = int(in_w * scale)
        work_h = int(in_h * scale)
        img_cv2 = cv2.resize(img_cv2, (work_w, work_h), interpolation=cv2.INTER_AREA)
        if target_width > 0:
            target_width = int(target_width * scale)
        if target_height > 0:
            target_height = int(target_height * scale)
        in_h, in_w = work_h, work_w

    cv2.imwrite(temp_img_path, img_cv2)

    if target_width <= 0:
        target_width = in_w
    if target_height <= 0:
        target_height = in_h

    if mask_b64:
        mask_cv2 = base64_to_cv2(mask_b64)
        mask_cv2 = cv2.resize(mask_cv2, (in_w, in_h))
        gray_mask = cv2.cvtColor(mask_cv2, cv2.COLOR_BGR2GRAY) if len(mask_cv2.shape) == 3 else mask_cv2
        _, binary_mask = cv2.threshold(gray_mask, 30, 255, cv2.THRESH_BINARY)
        cv2.imwrite(temp_mask_path, binary_mask)

    protect_mask_arg = ''
    object_mask_arg = ''

    if mode == 'object_removal' and temp_mask_path:
        object_mask_arg = temp_mask_path
        target_height = 0
        target_width = 0
    elif mode == 'protect' and temp_mask_path:
        protect_mask_arg = temp_mask_path

    try:
        carver = SeamCarver(
            filename=temp_img_path,
            out_height=target_height,
            out_width=target_width,
            protect_mask=protect_mask_arg,
            object_mask=object_mask_arg
        )
        carver.save_result(temp_out_path)

        result_img = cv2.imread(temp_out_path)
        if result_img is None:
            result_img = carver.out_image.astype(np.uint8)

        out_h, out_w = result_img.shape[:2]

        result_b64 = cv2_to_base64(result_img)
        energy_b64 = generate_energy_heatmap(result_img)
        seam_vis_b64 = find_seams_visualization(img_cv2)

        elapsed = round(time.time() - start_time, 3)

        for p in [temp_img_path, temp_out_path, temp_mask_path]:
            if p and os.path.exists(p):
                try: os.remove(p)
                except: pass

        return jsonify({
            'success': True,
            'result_image': result_b64,
            'energy_map': energy_b64,
            'seam_overlay': seam_vis_b64,
            'original_size': [in_w, in_h],
            'result_size': [out_w, out_h],
            'delta_width': out_w - in_w,
            'delta_height': out_h - in_h,
            'execution_time': f'{elapsed}s'
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Starting Optimized Seam Carving Web Application on http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)
