import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')  # 指定使用 Tkinter 作为后端（确保交互式显示）
import tkinter as tk
from tkinter import filedialog

from scipy.integrate import trapezoid

# ======================== 全局变量和常量 ========================
global_x = None
global_y = None
global_special_points = []
global_zero_points = []
global_m = 0.001
PEAK_COLORS = list(plt.cm.tab20.colors)  # 使用20色的tab20色表

# 轨道编号与名称的映射关系
ORBITAL_MAP = {
    1: 's',
    2: 'py',
    3: 'pz',
    4: 'px',
    5: 'dxy',
    6: 'dyz',
    7: 'dz2',
    8: 'dxz',
    9: 'dx2-y2',
    10: 'total'
}

# ======================== 通用功能函数 ========================
def load_file(title="Please select a file"):
    """打开文件选择对话框。

    用完立即销毁临时 root：早期版本留下的隐藏根窗口会一直存活（从不销毁），
    导致后续再建 tk.Tk() 时已非“第一个 root”，在回调中 destroy 会让 mainloop
    无法返回而卡死。这里用完即清，保证全程只有一个 Tk 实例。
    """
    file_path = ""
    root = tk.Tk()
    root.withdraw()
    try:
        file_path = filedialog.askopenfilename(
            title=title,
            filetypes=[("DAT files", "*.dat"), ("All files", "*.*")]
        )
    finally:
        try:
            root.destroy()
        except Exception:
            pass
        try:
            if tk._default_root is root:
                tk._default_root = None
        except Exception:
            pass
    return file_path

# ======================== 分峰功能相关函数 ========================
def convert_dat_to_csv_peak(dat_file_path, csv_file_path):
    """分峰功能专用：将.dat文件转换为.csv文件"""
    try:
        data = pd.read_csv(dat_file_path, sep='\s+', header=None) 
        data = data.apply(pd.to_numeric, errors='coerce')

        for col in range(1, data.shape[1]):
            if np.all(data.iloc[:, col].fillna(0) <= 0):
                data.iloc[:, col] = np.abs(data.iloc[:, col])

        data.to_csv(csv_file_path, index=False, header=False)
    except Exception as e:
        print("Error! Please try again.")

def calculate_slopes(x, y):
    slopes = []
    for i in range(len(x) - 1):
        slope = (y[i + 1] - y[i]) / (x[i + 1] - x[i])
        slopes.append(slope)
    return slopes

def find_special_points(slopes, y):
    special_points = []
    zero_points = []
    for i in range(1, len(slopes) - 1):
        left_slope = slopes[i - 1]
        right_slope = slopes[i]

        if left_slope < 0 and right_slope > 0:
            special_points.append(i)
        elif left_slope == 0 and right_slope == 0:
            left_neighbor_slope = slopes[i - 2:i]
            right_neighbor_slope = slopes[i + 1:i + 3]
            if (len(left_neighbor_slope) == 2 and all(slope != 0 for slope in left_neighbor_slope)) and \
                    (len(right_neighbor_slope) == 2 and all(slope != 0 for slope in right_neighbor_slope)):
                special_points.append(i)
        elif (left_slope == 0 and right_slope != 0 and y[i] == 0) or (left_slope != 0 and right_slope == 0 and y[i] == 0):
            zero_points.append(i)
        elif (left_slope == 0 and right_slope != 0 and y[i] != 0) or (left_slope != 0 and right_slope == 0 and y[i] != 0):
            special_points.append(i)

    return special_points, zero_points

def calculate_area_and_centroid(x, y, lower_limit, upper_limit):
    lower_index = np.searchsorted(x, lower_limit)
    upper_index = np.searchsorted(x, upper_limit)
    area = trapezoid(y[lower_index:upper_index], x[lower_index:upper_index])

    if area > 0:
        centroid_x = (1 / area) * trapezoid(x[lower_index:upper_index] * y[lower_index:upper_index], x[lower_index:upper_index])
    else:
        centroid_x = None

    return area, centroid_x

def plot_reversed_graph(x, y, zero_points, area_threshold=None, peak_areas=None):
    y_reversed = -y
    fig, ax = plt.subplots(figsize=(10, 6))

    if peak_areas is None:
        peak_areas = []
        for i in range(len(zero_points) - 1):
            lower_limit = x[zero_points[i]]
            upper_limit = x[zero_points[i + 1]]
            area, _ = calculate_area_and_centroid(x, y, lower_limit, upper_limit)
            peak_areas.append(area)

    ax.plot(x, y_reversed, label='_nolegend_', color='black', linewidth=2)

    colors = ['red', 'orange', 'yellow', 'green', 'cyan', 'blue', 'purple']
    area_count = 0
    
    for i in range(len(zero_points) - 1):
        start_idx = zero_points[i]
        end_idx = zero_points[i + 1]
        segment_x = x[start_idx:end_idx + 1]
        segment_y = y_reversed[start_idx:end_idx + 1]

        area = peak_areas[i] if peak_areas else trapezoid(segment_y, segment_x)
        should_fill = (area_threshold is None) or (area >= area_threshold)
        
        if should_fill and area != 0:
            area_count += 1
            color = colors[(area_count - 1) % len(colors)]
            ax.fill_between(segment_x, segment_y, color=color, alpha=0.5, 
                           label=f'Area {area_count}' + (f' ({area:.2e})' if area_threshold else ''))
            centroid_x = np.mean(segment_x)
            ax.plot([centroid_x, centroid_x], [0, -1], color='orange', linestyle='--')

    title = 'PDOS'
    if area_threshold is not None:
        title += f' | Area Threshold: {area_threshold:.2e}'
    plt.title(title)
    
    plt.xlabel('Energy')
    plt.ylabel('Electronic state density')
    plt.ylim(bottom=min(y_reversed) - 1, top=0)
    plt.xlim(left=min(x), right=max(x))
    plt.legend(loc='upper left')
    plt.grid(True)
    plt.show()
    
def plot_graph(x, y, special_points, zero_points, m, exclude_ranges, draw_line=False):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(x, y, label='Data Points', marker='o', s=1, color='blue')
    ax.plot(x, y, label='_nolegend_', color='black', linewidth=2)

    if draw_line:
        ax.axhline(y=m, color='blue', linestyle='--', label=f'y = {m}')

    for idx in special_points:
        if y[idx] < m:
            should_exclude = any(start <= x[idx] <= end for start, end in exclude_ranges)
            if not should_exclude:
                ax.scatter(x[idx], y[idx], color='red', s=10, label='Probably Points' if idx == special_points[0] else "")
                ax.plot([x[idx], x[idx]], [y[idx], 0], color='red', linewidth=2)

    for idx in zero_points:
        ax.scatter(x[idx], y[idx], color='black', s=10, label='Discontinuity Point' if idx == zero_points[0] else "")

    plt.title('PDOS')
    plt.xlabel('Energy')
    plt.ylabel('Electronic state density')
    plt.ylim(bottom=0)
    plt.legend(loc='upper left')
    plt.grid(True)
    plt.show()

def plot_colored_segments(x, y, zero_points):
    fig, ax = plt.subplots(figsize=(10, 6))

    for i in range(len(zero_points) - 1):
        start_idx = zero_points[i]
        end_idx = zero_points[i + 1]
        segment_x = x[start_idx:end_idx + 1]
        segment_y = y[start_idx:end_idx + 1]

        if np.all(segment_y == 0):
            ax.plot(segment_x, segment_y, color='black', linewidth=2)
            continue

        color = PEAK_COLORS[i % len(PEAK_COLORS)]
        ax.fill_between(segment_x, segment_y, color=color, alpha=0.5)
        ax.plot(segment_x, segment_y, color='black', linewidth=2)

    for idx in zero_points:
        ax.scatter(x[idx], y[idx], color='black', s=10, label='Discontinuity Point' if idx == zero_points[0] else "")

    plt.title('PDOS')
    plt.xlabel('Energy')
    plt.ylabel('Electronic state density')
    plt.ylim(bottom=0)
    plt.grid(True)
    plt.legend()
    plt.show()

def plot_special_and_zero_points(x, y, special_points, zero_points, show_labels=True, draw_centroids=False):
    fig, ax = plt.subplots(figsize=(10, 6))
    area_count = 0
    area_labels = []

    for i in range(len(zero_points) - 1):
        start_idx = zero_points[i]
        end_idx = zero_points[i + 1]
        segment_x = x[start_idx:end_idx + 1]
        segment_y = y[start_idx:end_idx + 1]

        area, _ = calculate_area_and_centroid(x, y, x[start_idx], x[end_idx])
        
        ax.plot(segment_x, segment_y, color='black', linewidth=2)
        color = PEAK_COLORS[(area_count - 1) % len(PEAK_COLORS)]
        ax.fill_between(segment_x, segment_y, color=color, alpha=0.5, label=f'Area {i + 1}')

        if area > 0:
            area_count += 1
            area_labels.append((f'Area {area_count}', color))

    legend_colors = [plt.Line2D([0], [0], color=color, lw=4) for _, color in area_labels]
    area_labels_text = [label for label, _ in area_labels]
    ax.legend(legend_colors, area_labels_text, loc='upper left')

    if show_labels:
        for idx in special_points:
            ax.scatter(x[idx], y[idx], color='red', s=10, label='Probably Points' if idx == special_points[0] else "")
            ax.text(x[idx], y[idx], str(special_points.index(idx) + 1), color='red', fontsize=10, ha='center')

        for idx in zero_points:
            ax.scatter(x[idx], y[idx], color='black', s=10, label='Discontinuity Point' if idx == zero_points[0] else "")
            ax.text(x[idx], y[idx], str(zero_points.index(idx) + 1), color='black', fontsize=10, ha='center')

    if draw_centroids:
        for i in range(len(zero_points) - 1):
            lower_limit = x[zero_points[i]]
            upper_limit = x[zero_points[i + 1]]
            area, centroid_x = calculate_area_and_centroid(x, y, lower_limit, upper_limit)

            if area > 0:
                ax.scatter(centroid_x, 0, color='orange', s=10, label='Centroid' if area_count == 1 else "")
                ax.plot([centroid_x, centroid_x], [0, np.max(y)], color='orange', linestyle='--')

    plt.title('PDOS')
    plt.xlabel('Energy')
    plt.ylabel('Electronic state density')
    plt.ylim(bottom=0)
    plt.grid(True)
    plt.show()

def count_non_zero_segments(x, y, zero_points):
    count = 0
    for i in range(len(zero_points) - 1):
        start_idx = zero_points[i]
        end_idx = zero_points[i + 1]
        segment_y = y[start_idx:end_idx + 1]
        if np.all(segment_y == 0):
            continue
        count += 1
    return count

def calculate_and_update_peak_areas(x, y, zero_points):
    peak_areas = []
    for i in range(len(zero_points) - 1):
        if zero_points[i] >= len(x) or zero_points[i+1] >= len(x):
            continue
        lower_limit = x[zero_points[i]]
        upper_limit = x[zero_points[i + 1]]
        area, centroid_x = calculate_area_and_centroid(x, y, lower_limit, upper_limit)
        if centroid_x is None:
            centroid_x = 0.0
        peak_areas.append((area, centroid_x))
    return peak_areas

def plot_combined_graph(x_dw, y_dw, zero_points_dw, special_points_dw, 
                       x_up, y_up, zero_points_up, special_points_up,
                       area_threshold_dw=None, area_threshold_up=None):
    fig, ax = plt.subplots(figsize=(12, 8))

    x_dw_array = np.array(x_dw)
    y_dw_array = np.array(y_dw)
    x_up_array = np.array(x_up)
    y_up_array = np.array(y_up)
    
    def calculate_segment_area(x, y, start_idx, end_idx):
        seg_x = x[start_idx:end_idx+1]
        seg_y = np.abs(y[start_idx:end_idx+1])
        area = trapezoid(seg_y, seg_x)
        centroid_x = trapezoid(seg_x * seg_y, seg_x) / area if area > 0 else None
        return area, centroid_x
    
    all_peaks = []
    color_index = 0
    
    for i in range(len(zero_points_dw)-1):
        area, centroid = calculate_segment_area(
            x_dw_array, y_dw_array, zero_points_dw[i], zero_points_dw[i+1])
        
        if area_threshold_dw is None or area >= area_threshold_dw:
            color = PEAK_COLORS[color_index % len(PEAK_COLORS)]
            all_peaks.append({
                'type': 'down',
                'original_index': i+1,
                'area': area,
                'centroid_x': centroid,
                'segment_x': x_dw_array[zero_points_dw[i]:zero_points_dw[i+1]+1],
                'segment_y': -y_dw_array[zero_points_dw[i]:zero_points_dw[i+1]+1],
                'raw_y': y_dw_array[zero_points_dw[i]:zero_points_dw[i+1]+1],
                'color': color
            })
            color_index += 1
    
    for i in range(len(zero_points_up)-1):
        area, centroid = calculate_segment_area(
            x_up_array, y_up_array, zero_points_up[i], zero_points_up[i+1])
        
        if area_threshold_up is None or area >= area_threshold_up:
            color = PEAK_COLORS[color_index % len(PEAK_COLORS)]
            all_peaks.append({
                'type': 'up',
                'original_index': i+1,
                'area': area,
                'centroid_x': centroid,
                'segment_x': x_up_array[zero_points_up[i]:zero_points_up[i+1]+1],
                'segment_y': y_up_array[zero_points_up[i]:zero_points_up[i+1]+1],
                'raw_y': y_up_array[zero_points_up[i]:zero_points_up[i+1]+1],
                'color': color
            })
            color_index += 1
    
    all_peaks.sort(key=lambda x: -x['area'])
    combined_total = sum(peak['area'] for peak in all_peaks)
    for peak in all_peaks:
        peak['percentage'] = (peak['area'] / combined_total) * 100
    
    ax.plot(x_dw_array, -y_dw_array, color='black', linewidth=1, alpha=0.5)
    ax.plot(x_up_array, y_up_array, color='black', linewidth=1, alpha=0.5)
    
    # 添加X=0处的垂直线（费米能级）
    ax.axvline(x=0, color='black', linestyle='--', linewidth=2, label=r'$E_F$')
    
    legend_handles = []
    for i, peak in enumerate(all_peaks):
        color = peak['color']
        
        if peak['type'] == 'down':
            fill = ax.fill_between(peak['segment_x'], 0, peak['segment_y'],
                                  color=color, alpha=0.6)
            if peak['centroid_x'] is not None:
                ax.plot([peak['centroid_x'], peak['centroid_x']], [0, -1],
                       color=color, linestyle='--', alpha=0.7)
        else:
            fill = ax.fill_between(peak['segment_x'], 0, peak['segment_y'],
                                  color=color, alpha=0.6)
            if peak['centroid_x'] is not None:
                ax.plot([peak['centroid_x'], peak['centroid_x']], [0, 1],
                       color=color, linestyle='--', alpha=0.7)
        
        label = f"Peak {i+1}: {peak['percentage']:.1f}%"
        legend_handles.append(
            plt.Rectangle((0,0), 1, 1, fc=color, alpha=0.6, label=label))
    
    plt.title('PDOS', pad=20)
    plt.xlabel('Energy')
    plt.ylabel('Electronic state density')
    plt.ylim(min(-y_dw_array.min(), y_up_array.min())*1.1, 
             max(-y_dw_array.max(), y_up_array.max())*1.1)
    plt.xlim(min(x_dw_array.min(), x_up_array.min()), 
             max(x_dw_array.max(), x_up_array.max()))
    
    # 将费米能级标记添加到图例
    legend_handles.insert(0, plt.Line2D([0], [0], color='black', linestyle='--', 
                                        linewidth=2, label=r'$E_F$'))
    
    legend = plt.legend(handles=legend_handles,
                       loc='center left',
                       bbox_to_anchor=(1.05, 0.5),
                       title="Peak Contribution",
                       framealpha=0.8)
    plt.setp(legend.get_title(), fontsize=10)
    
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.tight_layout()
    
    print("\n=== Peak Area Analysis Report ===")
    print(f"Total DOS Area: {combined_total:.4e}")
    print("Rank | Area      | %    | Energy Range")
    print("-"*60)
    for i, peak in enumerate(all_peaks, 1):
        erange = f"{peak['segment_x'][0]:.2f}-{peak['segment_x'][-1]:.2f} eV"
        print(f"{i:4d} | {peak['area']:.2e} | {peak['percentage']:5.2f}% | "
              f"{erange}")
    
    plt.show()
    
def plot_threshold_filtered(x, y, zero_points, peak_areas, area_threshold):
    fig, ax = plt.subplots(figsize=(10, 6))

    valid_peaks = []
    for i in range(len(zero_points)-1):
        area, centroid = peak_areas[i]
        if area >= area_threshold:
            valid_peaks.append((i, area, centroid))

    ax.plot(x, y, 'k-', lw=1, alpha=0.3)

    for idx, (i, area, centroid) in enumerate(valid_peaks):
        start_idx = zero_points[i]
        end_idx = zero_points[i+1]
        seg_x = x[start_idx:end_idx+1]
        seg_y = y[start_idx:end_idx+1]
        
        color = PEAK_COLORS[idx % len(PEAK_COLORS)]
        ax.fill_between(seg_x, 0, seg_y, color=color, alpha=0.6,
                      label=f'Peak {idx+1}: {area:.2e}')
        
        if centroid is not None:
            ax.axvline(x=centroid, color=color, ls='--', alpha=0.8)

    plt.title(f'PDOS (Area ≥ {area_threshold:.2e})')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    return valid_peaks

def plot_reversed_threshold_filtered(x, y, zero_points, peak_areas, area_threshold):
    y_reversed = -y
    fig, ax = plt.subplots(figsize=(10, 6))

    valid_peaks = [
        (i, area, centroid) 
        for i, (area, centroid) in enumerate(peak_areas) 
        if area >= area_threshold
    ]
    
    ax.plot(x, y_reversed, 'k-', lw=1)
    
    for idx, (i, area, centroid) in enumerate(valid_peaks):
        seg_x = x[zero_points[i]:zero_points[i+1]+1]
        seg_y = y_reversed[zero_points[i]:zero_points[i+1]+1]
        
        ax.fill_between(seg_x, 0, seg_y, 
                        color = PEAK_COLORS[idx % len(PEAK_COLORS)],
                        alpha=0.6,
                        label=f'Peak {idx+1}: {area:.2e}')
        
        if centroid:
            ax.axvline(centroid, color='red', linestyle='--', alpha=0.5)
            
    plt.title(f'Spin-down PDOS (Reversed) | Threshold: {area_threshold:.2e}')
    plt.legend()
    plt.grid(True)
    plt.show()
    return valid_peaks
    
def plot_colored_segments_with_threshold(x, y, zero_points, area_threshold):
    peak_areas = []
    for i in range(len(zero_points)-1):
        lower = x[zero_points[i]]
        upper = x[zero_points[i+1]]
        peak_areas.append(calculate_area_and_centroid(x, y, lower, upper))
    
    return plot_threshold_filtered(x, y, zero_points, peak_areas, area_threshold)
           
def main_dw():
    global global_x, global_y, global_special_points, global_zero_points, global_m
    print("Please click on a [spin-down] .dat file.")  
    dat_file_path = load_file("Please click on a [spin-down] .dat file.")
    if not dat_file_path:
        print("Not click file!")
        return None

    csv_file_path = os.path.splitext(dat_file_path)[0] + '.csv'
    convert_dat_to_csv_peak(dat_file_path, csv_file_path)

    try:
        if csv_file_path.endswith('.xlsx'):
            data = pd.read_excel(csv_file_path)
        elif csv_file_path.endswith('.csv'):
            data = pd.read_csv(csv_file_path)
        else:
            print("Not .dat file!")
            return None
    except:
        print("Not .dat file!")
        return None

    global_x = data.iloc[:, 0].values

    while True:
        y_input = input("""Please select a [track] to draw.\nPlease input the corresponding number.\ns == 1\npy == 2  pz == 3  px == 4\ndxy == 5  dyz == 6  dz2 == 7  dxz == 8  dx2-y2 == 9\ntotal == 10\n:""")
        if y_input in ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]:
            global_y = data.iloc[:, int(y_input)].values
            break
        else:
            print("Incorrect input!")

    slopes = calculate_slopes(global_x, global_y)
    global_special_points, global_zero_points = find_special_points(slopes, global_y)

    while True:
        user_input = input("Please input a desired [height threshold].\nOr input [y] to end the operation.\n:")
        if user_input.lower() == 'y':
            peak_areas = calculate_and_update_peak_areas(global_x, global_y, global_zero_points)
            segment_count = sum(1 for a, _ in peak_areas if a > 1e-10)
            
            print(f"The distribution of peaks is complete.\nCurrently the number of peaks is {segment_count}.")

            global_special_points = [idx for idx in global_special_points if abs(global_y[idx]) <= global_m]

            plot_colored_segments(global_x, global_y, global_zero_points)

            while True:
                satisfaction = input("Are you satisfied with the current division? [y/n]\n:")
                if satisfaction.lower() == 'y':
                    print("Operation completed!")

                    peak_areas = calculate_and_update_peak_areas(global_x, global_y, global_zero_points)

                    area_count = 0
                    for area, centroid_x in peak_areas:
                        if area > 1e-10 and not np.isnan(area):
                            display_centroid = centroid_x if centroid_x is not None else 0.0
                            area_count += 1
                            print(f"Area {area_count}:\n The area is {area:.2e}.\nThe x-coordinate of the centroid is {display_centroid:.2f}.")

                    plot_special_and_zero_points(global_x, global_y, global_special_points, global_zero_points, show_labels=False, draw_centroids=True)

                    current_threshold = None
                    filtered_peaks = []
                    while True:
                        threshold_input = input("Whether to set an [area threshold]? [y/n]\n:")
                        if threshold_input.lower() == 'n':
                            if current_threshold is not None:
                                plot_reversed_threshold_filtered(global_x, global_y, global_zero_points, peak_areas, current_threshold)
                            else:
                                plot_reversed_graph(global_x, global_y, global_zero_points)
                            break
                        elif threshold_input.lower() == 'y':
                            while True:
                                try:
                                    area_threshold = float(input("Please input an area threshold.\nAnd please input a positive number.\n："))
                                    if area_threshold > 0:
                                        break
                                    else:
                                        print("Incorrect input!")
                                except ValueError:
                                    print("Incorrect input!")

                            filtered_peaks = []
                            for i, (area, centroid_x) in enumerate(peak_areas):
                                if area >= area_threshold and not np.isnan(area):
                                    if centroid_x is None:
                                        centroid_x = 0.0
                                    filtered_peaks.append({
                                        'index': i,
                                        'area': area,
                                        'centroid': centroid_x,
                                        'range': (global_x[global_zero_points[i]], global_x[global_zero_points[i+1]])
                                    })

                            print(f"Currently the number of peaks is {len(filtered_peaks)}.")
                            for i, peak in enumerate(filtered_peaks, 1):
                                print(f"Peak {i}:\n Area: {peak['area']:.2e}\n Centroid: {peak['centroid']:.2f}")

                            valid_peaks = plot_reversed_threshold_filtered(global_x, global_y, global_zero_points, peak_areas, area_threshold)
                            current_threshold = area_threshold

                    result = {
                        'x': global_x.tolist(),
                        'y': global_y.tolist(),
                        'special_points': list(global_special_points),
                        'zero_points': list(global_zero_points),
                        'area_threshold': current_threshold,
                        'peak_areas': [(a, c) for a, c in peak_areas if a > 1e-10 and not np.isnan(a)],
                        'filtered_peaks': filtered_peaks
                    }
                    return result

                elif satisfaction.lower() == 'n':
                    print("Please redistribute the peaks.")
                    plt.close()
                    plot_special_and_zero_points(global_x, global_y, global_special_points, global_zero_points, show_labels=True, draw_centroids=False)

                    while True:
                        special_change_input = input("Whether to transform certain [possible points]?\nPlease input the corresponding number.\nInput commas in English to separate numbers.\nOr input [0] to end the operation.\n:")
                        if special_change_input.strip() == "0":
                            break
                        else:
                            try:
                                new_special_points = list(map(int, special_change_input.split(',')))
                                new_special_indices = [global_special_points[i - 1] for i in new_special_points if 0 < i <= len(global_special_points)]
                                global_zero_points.extend(new_special_indices)
                                global_special_points = [idx for idx in global_special_points if idx not in new_special_indices]
                                break
                            except (ValueError, IndexError):
                                print("Incorrect input!")

                    while True:
                        zero_change_input = input("Whether to transform certain [discontinuity points]?\nPlease input the corresponding number.\nInput commas in English to separate numbers.\nOr input [0] to end the operation.\n:")
                        if zero_change_input.strip() == "0":
                            break
                        else:
                            try:
                                new_zero_points = list(map(int, zero_change_input.split(',')))
                                new_zero_indices = [global_zero_points[i - 1] for i in new_zero_points if 0 < i <= len(global_zero_points)]
                                global_special_points.extend(new_zero_indices)
                                global_zero_points = [idx for idx in global_zero_points if idx not in new_zero_indices]
                                break
                            except (ValueError, IndexError):
                                print("Incorrect input!")

                    global_special_points.sort(key=lambda idx: global_x[idx])
                    global_zero_points.sort(key=lambda idx: global_x[idx])
                    
                    global_special_points = list(dict.fromkeys(global_special_points))
                    global_zero_points = list(dict.fromkeys(global_zero_points))
                    
                    peak_areas = calculate_and_update_peak_areas(global_x, global_y, global_zero_points)
                    new_segment_count = sum(1 for a, _ in peak_areas if a > 1e-10)
                    
                    print(f"Currently the number of peaks is {new_segment_count}.")
                    plot_special_and_zero_points(global_x, global_y, global_special_points, global_zero_points, show_labels=True, draw_centroids=False)

            break
        
        if user_input.strip() == "":
            global_m = 0.001
            print("No input! Using default threshold =", global_m)
        else:
            try:
                global_m = float(user_input)
            except ValueError:
                print("Incorrect input!")
                continue
        
        plot_graph(global_x, global_y, global_special_points, global_zero_points, global_m, [], draw_line=True)

def main_up():
    global global_x, global_y, global_special_points, global_zero_points, global_m
    print("Please click on a [spin-up] .dat file.")  
    dat_file_path = load_file("Please click on a [spin-up] .dat file.")
    if not dat_file_path:
        print("Not click file!")
        return None

    csv_file_path = os.path.splitext(dat_file_path)[0] + '.csv'
    convert_dat_to_csv_peak(dat_file_path, csv_file_path)

    try:
        if csv_file_path.endswith('.xlsx'):
            data = pd.read_excel(csv_file_path)
        elif csv_file_path.endswith('.csv'):
            data = pd.read_csv(csv_file_path)
        else:
            print("Not .dat file!")
            return None
    except:
        print("Not .dat file!")
        return None

    global_x = data.iloc[:, 0].values

    while True:
        y_input = input("""Please select a [track] to draw.\nPlease input the corresponding number.\ns == 1\npy == 2  pz == 3  px == 4\ndxy == 5  dyz == 6  dz2 == 7  dxz == 8  dx2-y2 == 9\ntotal == 10\n:""")
        if y_input in ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]:
            global_y = data.iloc[:, int(y_input)].values
            break
        else:
            print("Incorrect input!")

    slopes = calculate_slopes(global_x, global_y)
    global_special_points, global_zero_points = find_special_points(slopes, global_y)

    while True:
        user_input = input("Please input a desired [height threshold].\nOr input [y] to end the operation.\n:")
        if user_input.lower() == 'y':
            peak_areas = calculate_and_update_peak_areas(global_x, global_y, global_zero_points)
            segment_count = sum(1 for a, _ in peak_areas if a > 1e-10)
            
            print(f"The distribution of peaks is complete.\nCurrently the number of peaks is {segment_count}.")

            global_special_points = [idx for idx in global_special_points if abs(global_y[idx]) <= global_m]

            plot_colored_segments(global_x, global_y, global_zero_points)

            while True:
                satisfaction = input("Are you satisfied with the current division? [y/n]\n:")
                if satisfaction.lower() == 'y':
                    print("Operation completed!")

                    peak_areas = calculate_and_update_peak_areas(global_x, global_y, global_zero_points)

                    area_count = 0
                    for area, centroid_x in peak_areas:
                        if area > 1e-10 and not np.isnan(area):
                            display_centroid = centroid_x if centroid_x is not None else 0.0
                            area_count += 1
                            print(f"Area {area_count}:\n The area is {area:.2e}.\nThe x-coordinate of the centroid is {display_centroid:.2f}.")

                    plot_special_and_zero_points(global_x, global_y, global_special_points, global_zero_points, show_labels=False, draw_centroids=True)

                    current_threshold = None
                    filtered_peaks = []
                    while True:
                        threshold_input = input("Whether to set an [area threshold]? [y/n]\n:")
                        if threshold_input.lower() == 'n':
                            if current_threshold is not None:
                                plot_threshold_filtered(global_x, global_y, global_zero_points, peak_areas, current_threshold)
                                plt.show()
                            else:
                                plot_colored_segments(global_x, global_y, global_zero_points)
                                plt.show()
                            break
                        elif threshold_input.lower() == 'y':
                            while True:
                                try:
                                    area_threshold = float(input("Please input an area threshold.\nAnd please input a positive number.\n："))
                                    if area_threshold > 0:
                                        break
                                    else:
                                        print("Incorrect input!")
                                except ValueError:
                                    print("Incorrect input!")

                            filtered_peaks = []
                            for i, (area, centroid_x) in enumerate(peak_areas):
                                if area >= area_threshold and not np.isnan(area):
                                    if centroid_x is None:
                                        centroid_x = 0.0
                                    filtered_peaks.append({
                                        'index': i,
                                        'area': area,
                                        'centroid': centroid_x,
                                        'range': (global_x[global_zero_points[i]], global_x[global_zero_points[i+1]])
                                    })

                            print(f"Currently the number of peaks is {len(filtered_peaks)}.")
                            for i, peak in enumerate(filtered_peaks, 1):
                                print(f"Peak {i}:\n Area: {peak['area']:.2e}\n Centroid: {peak['centroid']:.2f}.")

                            plot_threshold_filtered(global_x, global_y, global_zero_points, peak_areas, area_threshold)
                            plt.show()
                            current_threshold = area_threshold

                    result = {
                        'x': global_x.tolist(),
                        'y': global_y.tolist(),
                        'special_points': list(global_special_points),
                        'zero_points': list(global_zero_points),
                        'area_threshold': current_threshold,
                        'peak_areas': [(a, c) for a, c in peak_areas if a > 1e-10 and not np.isnan(a)],
                        'filtered_peaks': filtered_peaks
                    }
                    return result

                elif satisfaction.lower() == 'n':
                    print("Please redistribute the peaks.")
                    plt.close()
                    plot_special_and_zero_points(global_x, global_y, global_special_points, global_zero_points, show_labels=True, draw_centroids=False)

                    while True:
                        special_change_input = input("Whether to transform certain [possible points]?\nPlease input the corresponding number.\nInput commas in English to separate numbers.\nOr input [0] to end the operation.\n:")
                        if special_change_input.strip() == "0":
                            break
                        else:
                            try:
                                new_special_points = list(map(int, special_change_input.split(',')))
                                new_special_indices = [global_special_points[i - 1] for i in new_special_points if 0 < i <= len(global_special_points)]
                                global_zero_points.extend(new_special_indices)
                                global_special_points = [idx for idx in global_special_points if idx not in new_special_indices]
                                break
                            except (ValueError, IndexError):
                                print("Incorrect input!")

                    while True:
                        zero_change_input = input("Whether to transform certain [discontinuity points]?\nPlease input the corresponding number.\nInput commas in English to separate numbers.\nOr input [0] to end the operation.\n:")
                        if zero_change_input.strip() == "0":
                            break
                        else:
                            try:
                                new_zero_points = list(map(int, zero_change_input.split(',')))
                                new_zero_indices = [global_zero_points[i - 1] for i in new_zero_points if 0 < i <= len(global_zero_points)]
                                global_special_points.extend(new_zero_indices)
                                global_zero_points = [idx for idx in global_zero_points if idx not in new_zero_indices]
                                break
                            except (ValueError, IndexError):
                                print("Incorrect input!")

                    global_special_points.sort(key=lambda idx: global_x[idx])
                    global_zero_points.sort(key=lambda idx: global_x[idx])
                    
                    global_special_points = list(dict.fromkeys(global_special_points))
                    global_zero_points = list(dict.fromkeys(global_zero_points))
                    
                    peak_areas = calculate_and_update_peak_areas(global_x, global_y, global_zero_points)
                    new_segment_count = sum(1 for a, _ in peak_areas if a > 1e-10)
                    
                    print(f"Currently the number of peaks is {new_segment_count}.")
                    plot_special_and_zero_points(global_x, global_y, global_special_points, global_zero_points, show_labels=True, draw_centroids=False)

            break
        
        if user_input.strip() == "":
            global_m = 0.001
            print("No input! Using default threshold =", global_m)
        else:
            try:
                global_m = float(user_input)
            except ValueError:
                print("Incorrect input!")
                continue
        
        plot_graph(global_x, global_y, global_special_points, global_zero_points, global_m, [], draw_line=True)

# ======================== 氧化态分析相关函数 ========================
def convert_dat_to_csv_oxidation(dat_file_path, csv_file_path):
    """氧化态分析专用：将.dat文件转换为.csv文件，支持跳过非数字的首行"""
    try:
        with open(dat_file_path, 'r') as f:
            first_line = f.readline().strip()
        
        skip_first_line = False
        if first_line:
            parts = first_line.split()
            try:
                [float(part) for part in parts]
                skip_first_line = False
            except ValueError:
                skip_first_line = True
        
        if skip_first_line:
            data = pd.read_csv(dat_file_path, sep='\s+', header=None, skiprows=1)
        else:
            data = pd.read_csv(dat_file_path, sep='\s+', header=None)
        
        data = data.apply(pd.to_numeric, errors='coerce')
        data.to_csv(csv_file_path, index=False, header=False)
        return True
    except Exception as e:
        print("Error!")
        return False

def load_csv_data(csv_path):
    """读取CSV文件数据"""
    try:
        data = pd.read_csv(csv_path, header=None)
        return data
    except Exception as e:
        print("Error!")
        return None

def select_orbit_columns(data1, data2):
    """让用户选择多个要处理的轨道列（英文逗号分隔）"""
    if data1.shape[1] != data2.shape[1]:
        print("Error!")
        return None
    
    max_col = data1.shape[1] - 1
    if max_col < 1:
        print("Error!")
        return None
    
    while True:
        y_input = input("""Please select [tracks] to draw.\nInput commas in English to separate numbers.\ns == 1\npy == 2  pz == 3  px == 4\ndxy == 5  dyz == 6  dz2 == 7  dxz == 8  dx2-y2 == 9\ntotal == 10\n:""")
        input_parts = [part.strip() for part in y_input.split(',') if part.strip()]
        
        if not input_parts:
            print("Incorrect input! Please enter at least one track number.")
            continue
            
        valid = True
        cols = []
        for part in input_parts:
            if part not in ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]:
                valid = False
                break
            col = int(part)
            if not (1 <= col <= max_col):
                print("Incorrect input!")
                valid = False
                break
            cols.append(col)
        
        if valid:
            unique_cols = []
            for col in cols:
                if col not in unique_cols:
                    unique_cols.append(col)
            return unique_cols
        else:
            print("Incorrect input!")

def calculate_area(x, y):
    """计算曲线下的面积（积分）"""
    return trapezoid(y, x)

def plot_data_and_calculate_area(x1, y1, x2, y2, col):
    """绘制单个轨道列的图形并计算面积，增加数据有效性检查"""
    def clean_data(data):
        return data[~np.isnan(data) & ~np.isinf(data)]
    
    x1_clean = clean_data(x1)
    y1_clean = clean_data(y1)
    x2_clean = clean_data(x2)
    y2_clean = clean_data(y2)
    
    if len(x1_clean) < 2 or len(y1_clean) < 2 or len(x2_clean) < 2 or len(y2_clean) < 2:
        orbital_name = ORBITAL_MAP.get(col, f'Column {col}')
        print("Error!")
        area1 = calculate_area(x1, y1)
        area2 = calculate_area(x2, y2)
        area1_abs = abs(area1)
        area2_abs = abs(area2)
        total_area = area1_abs + area2_abs
        return area1, area2, total_area
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.scatter(x1_clean, y1_clean, marker='o', s=1, color='black', label='spin-down data')
    ax.plot(x1_clean, y1_clean, color='black', linewidth=2)
    ax.scatter(x2_clean, y2_clean, marker='o', s=1, color='black', label='spin-up data')
    ax.plot(x2_clean, y2_clean, color='black', linewidth=2)
    
    orbital_name = ORBITAL_MAP.get(col, f'Column {col}')
    plt.title(f'PDOS for {orbital_name}')
    plt.xlabel('Energy')
    plt.ylabel('Electronic state density')
    plt.grid(True)
    plt.legend(loc='upper left')
    
    all_y = np.concatenate([y1_clean, y2_clean])
    all_x = np.concatenate([x1_clean, x2_clean])
    y_min, y_max = all_y.min(), all_y.max()
    x_min, x_max = all_x.min(), all_x.max()
    
    y_range = y_max - y_min
    x_range = x_max - x_min
    
    y_pad = y_range * 0.1 if y_range != 0 else 0.1
    x_pad = x_range * 0.1 if x_range != 0 else 0.1
    
    plt.ylim(y_min - y_pad, y_max + y_pad)
    plt.xlim(x_min - x_pad, x_max + x_pad)
    
    plt.tight_layout()
    plt.show()
    
    area1 = calculate_area(x1, y1)
    area2 = calculate_area(x2, y2)
    
    area1_abs = abs(area1)
    area2_abs = abs(area2)
    total_area = area1_abs + area2_abs
    
    print(f"\nThe integral result of {orbital_name}:")
    print(f"The spin-down part: {area1_abs:.2f}")
    print(f"The spin-up part: {area2_abs:.2f}")
    print(f"The total area: {total_area:.2f}")
    
    return area1, area2, total_area

def format_oxidation_number(value, is_integer=False):
    """格式化氧化数，正数前加'+',负数保持'-'"""
    if is_integer:
        formatted = f"{int(round(value))}"
    else:
        formatted = f"{value:.2f}"
    
    if float(value) > 0:
        return f"+{formatted}"
    elif float(value) == 0:
        return formatted if is_integer else "0.00"
    else:
        return formatted

def build_area_summary_text(all_results, threshold=0.50,
                            base_electrons=None, raw_occupied_total=None):
    """构造各轨道“积分大小 + 占比 + 占据态分类 + 氧化态”的汇总表格文本（对话框与控制台共用）。

    base_electrons      : 基态价电子数（用户输入）。为 None 时跳过氧化态区块。
    raw_occupied_total  : 不做阈值过滤的“全部费米面下积分”之和，作为氧化数口径 [B] 的对照。
                          为 None 时只显示口径 [A]。
    """
    header = (f"{'Orbital':<9} {'Spin':<10} {'Occupied':>11} {'Unoccupied':>11} "
              f"{'Total':>11} {'Occ%':>8} {'Unocc%':>8} {'Share%':>8} "
              f"{'e- in occ':>10} {'e- in unocc':>12}  {'State':<11}")
    lines = []
    # 检测 'total' 与各轨道同时被选 -> 电子数被重复累加，给出醒目警告
    has_total = any(r.get('name') == 'total' for r in all_results['columns'])
    has_orbital = any(r.get('name') != 'total' for r in all_results['columns'])
    if has_total and has_orbital:
        lines.append("WARNING: 'total' selected together with individual orbitals -- "
                     "the electron count is DOUBLE-COUNTED (see the 'total' row)!")
        lines.append("")
    lines.append(header)
    lines.append("-" * len(header))
    for r in all_results['columns']:
        first = True
        for spin, tag in (('spin-up', 'pos'), ('spin-down', 'neg')):
            # Share% 为该轨道（两个自旋合计）占总电子数的比例，只在 spin-up 行显示一次
            share = f"{r.get('ratio', 0.0):>7.2f}%" if first else " " * 8
            label = r['name'] if first else ''
            first = False
            lines.append(
                f"{label:<9} {spin:<10} "
                f"{r['area_' + tag]:>11.4f} {r['unocc_area_' + tag]:>11.4f} "
                f"{r['total_int_' + tag]:>11.4f} "
                f"{r['ratio_occ_' + tag] * 100:>7.2f}% {r['ratio_unocc_' + tag] * 100:>7.2f}% "
                f"{share} "
                f"{r.get('occstate_' + tag, 0.0):>10.4f} {r.get('unoccstate_' + tag, 0.0):>12.4f}  "
                f"{r['class_' + tag]:<11}")
    lines.append("-" * len(header))
    lines.append(f"Rule : occupied ratio > {threshold * 100:.0f}% => occupied state ; "
                 f"unoccupied ratio > {threshold * 100:.0f}% => unoccupied state.")
    lines.append(f"Note : 'Occupied/Unoccupied' are integrals below/above the Fermi level (x<0 / x>0).")
    lines.append(f"Note : 'Share%' is this orbital's share of the counted electrons, "
                 f"not its occupancy ratio.")
    # 整峰归属：每个自旋通道（离散图像下的一个能级）整段二选一归入两个桶之一
    occ_state_total = sum(r.get('occstate_pos', 0.0) + r.get('occstate_neg', 0.0)
                          for r in all_results['columns'])
    unocc_state_total = sum(r.get('unoccstate_pos', 0.0) + r.get('unoccstate_neg', 0.0)
                            for r in all_results['columns'])
    lines.append(f"Note : 'e- in occ/unocc' = whole-channel assignment. Each spin channel is "
                 f"treated as one discrete level: if occupied -> its ENTIRE integral goes to "
                 f"'e- in occ'; if unoccupied -> the ENTIRE integral goes to 'e- in unocc'.")
    lines.append(f"[Whole-orbital] total e- in occupied states   = {occ_state_total:.4f}")
    lines.append(f"[Whole-orbital] total e- in unoccupied states = {unocc_state_total:.4f}")
    all_int = sum(r['total_int_pos'] + r['total_int_neg'] for r in all_results['columns'])
    if abs(occ_state_total + unocc_state_total - all_int) > 1e-9:
        lines.append(f"Note : {all_int - occ_state_total - unocc_state_total:.4f} e- belong to "
                     f"ambiguous (exactly ~50/50) channels and count in neither bucket.")
    lines.append(f"Total electrons (occupied states only) = {all_results['grand_total']:.4f}")

    # ---------------- 氧化态判定：价电子数 − 占据电子数 ----------------
    # 由于 50% 阈值会在“整段计入 / 整段丢弃”之间跳变，这里并列给出两种占据口径：
    #   [A] 按 50% 规则过滤后的占据电子数（与程序其它输出一致）
    #   [B] 全部费米能级以下积分之和（物理上“费米面以下即占据”，无阈值跳变）
    if base_electrons is not None:
        occ_rule = all_results['grand_total']
        ox_a = base_electrons - occ_rule
        lines.append("")
        lines.append("Oxidation number = (ground-state valence electrons) - (occupied electrons)")
        lines.append(f"  Valence electrons (ground state, input)          = {base_electrons:.4f}")
        lines.append(f"  [A] Occupied electrons (50% rule applied)        = {occ_rule:.4f}")
        lines.append(f"      Oxidation number [A] = {base_electrons:.4f} - {occ_rule:.4f} = "
                     f"{format_oxidation_number(ox_a)}"
                     f"   (rounded: {format_oxidation_number(ox_a, is_integer=True)})")
        if raw_occupied_total is not None:
            ox_b = base_electrons - raw_occupied_total
            lines.append(f"  [B] Occupied electrons (all below-EF integrals)  = {raw_occupied_total:.4f}")
            lines.append(f"      Oxidation number [B] = {base_electrons:.4f} - {raw_occupied_total:.4f} = "
                         f"{format_oxidation_number(ox_b)}"
                         f"   (rounded: {format_oxidation_number(ox_b, is_integer=True)})")
            if abs(ox_a - ox_b) > 1e-9:
                lines.append(f"  Note : [A] follows the 50% rule above ; [B] counts every integral below "
                             f"the Fermi level. Difference = {ox_a - ox_b:+.4f}.")
            else:
                lines.append("  Note : [A] and [B] agree for the current selection.")
        # [C] 整峰归属口径：归入占据态的整段积分之和作占据电子数
        #     （每个通道要么整段算占据、要么整段算空，对应离散能级图像）
        ox_c = base_electrons - occ_state_total
        lines.append(f"  [C] Occupied electrons (whole-orbital assigned)     = {occ_state_total:.4f}")
        lines.append(f"      (the remaining {unocc_state_total:.4f} e- are assigned to unoccupied states)")
        lines.append(f"      Oxidation number [C] = {base_electrons:.4f} - {occ_state_total:.4f} = "
                     f"{format_oxidation_number(ox_c)}"
                     f"   (rounded: {format_oxidation_number(ox_c, is_integer=True)})")
        lines.append("  Note : [A][B] integrate only BELOW the Fermi level; [C] assigns each whole "
                     "channel to one state.")

    return "\n".join(lines)


_clipboard_tk_root = None


def copy_text_to_clipboard(text):
    """把文本写入系统剪贴板，成功返回 True。

    优先用 Windows 原生剪贴板（ctypes；内容由系统持有，本进程退出后依然可粘贴），
    失败时回退到 Tk 剪贴板。图窗内文字无法选中，靠此函数把内容取出。
    """
    # ---------- 方式 1：Windows 原生剪贴板 ----------
    if os.name == 'nt':
        try:
            import ctypes
            from ctypes import wintypes
            CF_UNICODETEXT = 13
            GMEM_MOVEABLE = 0x0002
            user32 = ctypes.WinDLL('user32', use_last_error=True)
            kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
            # 64 位下必须声明类型，否则句柄会被截断成 32 位
            kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
            kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
            kernel32.GlobalLock.restype = wintypes.LPVOID
            kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
            kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
            user32.OpenClipboard.argtypes = [wintypes.HWND]
            user32.OpenClipboard.restype = wintypes.BOOL
            user32.EmptyClipboard.restype = wintypes.BOOL
            user32.SetClipboardData.restype = wintypes.HANDLE
            user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
            user32.CloseClipboard.restype = wintypes.BOOL

            data = text.encode('utf-16-le') + b'\x00\x00'
            if not user32.OpenClipboard(None):
                raise OSError('OpenClipboard failed')
            try:
                user32.EmptyClipboard()
                handle = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
                if not handle:
                    raise OSError('GlobalAlloc failed')
                ptr = kernel32.GlobalLock(handle)
                if not ptr:
                    raise OSError('GlobalLock failed')
                ctypes.memmove(ptr, data, len(data))
                kernel32.GlobalUnlock(handle)
                if not user32.SetClipboardData(CF_UNICODETEXT, handle):
                    raise OSError('SetClipboardData failed')
            finally:
                user32.CloseClipboard()
            return True
        except Exception:
            pass  # 落到 Tk 回退方案

    # ---------- 方式 2：Tk 剪贴板（回退） ----------
    global _clipboard_tk_root
    try:
        root = tk._default_root
        if root is None:
            if _clipboard_tk_root is None:
                _clipboard_tk_root = tk.Tk()
                _clipboard_tk_root.withdraw()
            root = _clipboard_tk_root
        root.clipboard_clear()
        root.clipboard_append(text)
        root.update()
        return True
    except Exception:
        return False


def wrap_for_display(text, width=118):
    """把过长的行按宽度硬折行（仅用于图窗显示）。

    图窗是固定尺寸的静态文本，超宽的行会直接画到画布外看不见；这里按 118 列折行，
    并在续行加缩进保留层级观感。复制/保存/控制台仍使用未折行的原始文本。
    """
    out = []
    for raw_line in text.split("\n"):
        line = raw_line
        if len(line) <= width:
            out.append(line)
            continue
        first = True
        while len(line) > width:
            cut = line.rfind(" ", 0, width)
            if cut < 1:
                cut = width
            out.append(line[:cut].rstrip())
            indent = "" if first else " " * 7
            line = indent + line[cut:].strip()
            first = False
        out.append(line)
    return "\n".join(out)


def show_selectable_text_window(text, title="PDOS - Summary (selectable text)"):
    """用原生 Tk 文本窗显示汇总，支持鼠标自由框选后复制。

    关键点：必须用独立的 tk.Tk() 顶层窗口，不能做 load_file() 留下的隐藏根窗口的
    Toplevel —— Windows 下 Toplevel 依附 withdraw 的根窗口时不会显示，会让
    wait_window() 永久阻塞（历史踩坑）。这里独立根窗口 + mainloop，关闭后销毁，
    不影响后续 matplotlib 能级图。

    窗口内提供：鼠标拖选 + Ctrl+C、Ctrl+A 全选、右键菜单、
    [Copy all] / [Copy selection] / [Select all] / [Save TXT...] / [Close] 按钮。

    成功显示并关闭返回 True；无法创建窗口时返回 False（调用方回退图窗方案）。
    """
    try:
        root = tk.Tk()
    except Exception:
        return False
    # 本窗口是独立 tk.Tk()。关闭后必须把 _default_root 恢复原状：load_file() 留下的
    # 隐藏根窗口若被顶替，后续 matplotlib(TkAgg) 的 plt.show() 可能与事件循环错位而卡死。
    _prev_default_root = tk._default_root
    try:
        root.title(title)
        root.geometry("1100x740")

        status_var = tk.StringVar(
            value="Drag with the mouse to select any text, then press Ctrl+C to copy. "
                  "Ctrl+A = select all. Right-click for more options.")

        bar = tk.Frame(root)
        bar.pack(side='top', fill='x', padx=6, pady=(6, 0))
        body = tk.Frame(root)
        body.pack(side='top', fill='both', expand=True, padx=6, pady=4)

        vsb = tk.Scrollbar(body, orient='vertical')
        hsb = tk.Scrollbar(body, orient='horizontal')
        txt = tk.Text(body, wrap='none', font=('Consolas', 10),
                      yscrollcommand=vsb.set, xscrollcommand=hsb.set,
                      background='white', foreground='black')
        vsb.config(command=txt.yview)
        hsb.config(command=txt.xview)
        vsb.pack(side='right', fill='y')
        hsb.pack(side='bottom', fill='x')
        txt.pack(side='left', fill='both', expand=True)

        txt.insert('1.0', text)

        # 只读但可选中：保持 normal 状态（保证鼠标框选可用），拦截会改内容的按键
        NAV_KEYS = {'Left', 'Right', 'Up', 'Down', 'Home', 'End', 'Prior', 'Next',
                    'Shift_L', 'Shift_R', 'Control_L', 'Control_R',
                    'KP_Left', 'KP_Right', 'KP_Up', 'KP_Down'}

        def _on_key(event):
            ctrl = bool(event.state & 0x4)
            if ctrl and event.keysym.lower() in ('c', 'a'):
                return None                     # 交给下面的专用绑定
            if event.keysym in NAV_KEYS:
                return None                     # 允许移动光标/扩展选区
            return 'break'                      # 其余按键一律不修改内容

        def _copy_selection(event=None):
            try:
                sel = txt.get('sel.first', 'sel.last')
            except Exception:
                status_var.set("Nothing selected - drag the mouse over the text first.")
                return 'break'
            # 走 Win32 剪贴板：窗口关闭后内容依然可粘贴（Tk 剪贴板随窗口销毁会丢失）
            if not copy_text_to_clipboard(sel):
                root.clipboard_clear()
                root.clipboard_append(sel)
                root.update()
            status_var.set("Copied selection: %d characters." % len(sel))
            return 'break'

        def _select_all(event=None):
            txt.tag_add('sel', '1.0', 'end-1c')
            txt.mark_set('insert', '1.0')
            status_var.set("Selected all - press Ctrl+C to copy.")
            return 'break'

        def _copy_all(event=None):
            if not copy_text_to_clipboard(text):
                root.clipboard_clear()
                root.clipboard_append(text)
                root.update()
            status_var.set("Copied the whole summary: %d characters." % len(text))
            return 'break'

        def _save_txt(event=None):
            try:
                path = filedialog.asksaveasfilename(
                    parent=root, title="Save summary as text",
                    defaultextension='.txt', initialfile='PDOS_summary.txt',
                    filetypes=[("Text files", "*.txt"), ("All files", "*.*")])
                if not path:
                    status_var.set("Save cancelled.")
                    return
                with open(path, 'w', encoding='utf-8') as fh:
                    fh.write(text + "\n")
                status_var.set("Saved: " + path)
            except Exception as exc:
                status_var.set("Save failed: %s" % exc)

        def _close(event=None):
            # 先 quit() 再 destroy()：只调 destroy() 时 mainloop() 在个别情况下不返回，
            # 会让整个程序卡在汇总窗（经典 tkinter 坑）。quit 保证事件循环退出。
            try:
                root.quit()
            except Exception:
                pass
            try:
                root.destroy()
            except Exception:
                pass

        for label, cmd in (("Copy all", _copy_all),
                           ("Copy selection", _copy_selection),
                           ("Select all", _select_all),
                           ("Save TXT...", _save_txt),
                           ("Close", _close)):
            tk.Button(bar, text=label, command=cmd, width=15).pack(side='left', padx=3)

        tk.Label(root, textvariable=status_var, anchor='w',
                 fg='#004080').pack(side='top', fill='x', padx=8, pady=(2, 6))

        txt.bind('<Key>', _on_key)
        txt.bind('<Control-c>', _copy_selection)
        txt.bind('<Control-C>', _copy_selection)
        txt.bind('<Control-a>', _select_all)
        txt.bind('<Control-A>', _select_all)
        txt.bind('<Control-v>', lambda e: 'break')
        txt.bind('<Control-x>', lambda e: 'break')
        root.bind('<Control-a>', _select_all)
        root.bind('<Escape>', _close)
        # 点窗口右上角 X 也要保证 mainloop 退出
        root.protocol("WM_DELETE_WINDOW", _close)

        menu = tk.Menu(root, tearoff=0)
        menu.add_command(label="Copy selection", command=_copy_selection)
        menu.add_command(label="Select all", command=_select_all)
        menu.add_command(label="Copy all", command=_copy_all)
        menu.add_separator()
        menu.add_command(label="Save TXT...", command=_save_txt)

        def _popup(event):
            menu.tk_popup(event.x_root, event.y_root)
            return 'break'

        txt.bind('<Button-3>', _popup)

        txt.focus_set()
        try:
            root.lift()
        except Exception:
            pass
        root.mainloop()
        return True
    except Exception:
        return False
    finally:
        try:
            root.destroy()
        except Exception:
            pass
        # 恢复 _default_root，避免干扰后续 matplotlib 图窗
        try:
            tk._default_root = _prev_default_root
        except Exception:
            pass


def show_area_summary_dialog(all_results, threshold=0.50,
                             base_electrons=None, raw_occupied_total=None):
    """以图窗显示各轨道的积分大小、占比与氧化态。

    用 matplotlib 图窗承载表格文本（与脚本其余部分统一用 plt.show()），避免独立 Tk
    对话框与 matplotlib TkAgg 后端抢事件循环，也避免 load_file 建立的 Tk root 处于
    withdraw(隐藏)状态时，Toplevel 对话框在 Windows 下不显示而导致 wait_window 永久
    阻塞。无图形环境时回退为控制台打印。
    """
    text = build_area_summary_text(all_results, threshold, base_electrons, raw_occupied_total)
    # 三路保证内容可取出：
    #   ① 同时打印到终端（终端文字可任意选中复制）
    #   ② 弹出原生 Tk 文本窗：鼠标自由框选 + Ctrl+C / Ctrl+A / 右键菜单 / 按钮
    #   ③ 万一原生窗不可用，回退 matplotlib 图窗（内置 [Copy all] / [Save TXT...]）
    print("\n================ Orbital Integral & Occupancy Summary ================")
    print(text)
    print("=======================================================================")

    # ---------- 首选：原生可选文本窗口 ----------
    if show_selectable_text_window(
            text, "PDOS - Orbital Integral & Occupancy Summary  (selectable / copyable)"):
        return
    print("[Tip] The summary is printed above and shown in the popup window; "
          "you can select text with the mouse and press Ctrl+C to copy it.")

    # ---------- 回退：matplotlib 图窗 ----------
    try:
        display_text = wrap_for_display(text)
        n_lines = display_text.count("\n") + 1
        # 高度按 9pt 等宽行高(~0.15in)估算，并封顶在常见屏幕(1080p)可视高度内，
        # 避免窗口超屏后表格顶部被裁掉且无法滚动
        fig_h = min(max(n_lines * 0.16 + 1.6, 4.0), 9.8)
        fig, ax = plt.subplots(figsize=(12, fig_h))
        ax.axis('off')
        ax.set_title("PDOS - Orbital Integral & Occupancy Summary", fontsize=12, pad=10)
        # 文本整体放在按钮下方，坐标为 axes 比例
        ax.text(0.015, 0.955, display_text, family='monospace', fontsize=9,
                verticalalignment='top', horizontalalignment='left',
                transform=ax.transAxes)
        try:
            fig.canvas.manager.set_window_title("PDOS Summary")
        except Exception:
            pass
        plt.tight_layout()
        fig.subplots_adjust(top=0.93)

        # ---------------- [Copy all] / [Save TXT...] 按钮 ----------------
        try:
            from matplotlib.widgets import Button

            status = {'msg': ''}

            def _on_copy(event):
                if copy_text_to_clipboard(text):
                    status['msg'] = "Copied to clipboard."
                else:
                    status['msg'] = "Copy failed - use [Save TXT...] instead."
                print(status['msg'])
                ax.set_title("PDOS - Orbital Integral & Occupancy Summary   "
                             f"[{status['msg']}]", fontsize=12, pad=10)
                fig.canvas.draw_idle()

            def _on_save(event):
                try:
                    default_name = "PDOS_summary.txt"
                    path = filedialog.asksaveasfilename(
                        title="Save summary as text",
                        defaultextension=".txt",
                        initialfile=default_name,
                        filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
                    )
                    if not path:
                        status['msg'] = "Save cancelled."
                    else:
                        with open(path, "w", encoding="utf-8") as fh:
                            fh.write(text + "\n")
                        status['msg'] = f"Saved: {path}"
                except Exception as exc:
                    status['msg'] = f"Save failed: {exc}"
                print(status['msg'])
                ax.set_title("PDOS - Orbital Integral & Occupancy Summary   "
                             f"[{status['msg']}]", fontsize=12, pad=10)
                fig.canvas.draw_idle()

            btn_copy_ax = fig.add_axes([0.015, 0.955, 0.14, 0.045])
            btn_save_ax = fig.add_axes([0.175, 0.955, 0.14, 0.045])
            btn_copy = Button(btn_copy_ax, 'Copy all')
            btn_save = Button(btn_save_ax, 'Save TXT...')
            btn_copy.on_clicked(_on_copy)
            btn_save.on_clicked(_on_save)
        except Exception:
            # 极端情况下 widgets 不可用：终端已打印全文，信息不丢失
            pass

        plt.show()        # 阻塞至用户关闭图窗，行为与“点 OK”一致
        plt.close(fig)    # 关闭后清理，确保后续能级图是新图窗
    except Exception:
        # 无显示环境（如服务器/无图形界面）时回退为控制台输出，保证分析结果不丢失
        print("\n=== Orbital Integral & Occupancy Summary ===")
        print(text)

def main_oxidation_state():
    """氧化态分析主函数（修改后：计算轨道正负区域面积和形心，不计算总面积）"""

    # 同时，修改轨道名称的LaTeX语法为mathtext支持的格式：
    ORBITAL_LATEX = {
        "s":r"$\mathit{s}$",
        "px": r"$\mathit{p}_{x}$",
        "py": r"$\mathit{p}_{y}$",
        "pz": r"$\mathit{p}_{z}$",
        "dxy": r"$\mathit{d}_{xy}$",  # \mathit实现斜体d，_xy是下标
        "dz2": r"$\mathit{d}_{z^2}$",  # ^2是上标
        "dxz": r"$\mathit{d}_{xz}$",
        "dyz": r"$\mathit{d}_{yz}$",
        "dx2-y2": r"$\mathit{d}_{x^2-y^2}$",
        "total": r"$\mathit{total}$",
    }

    # 选择并转换文件
    print("Please click on a [spin-down] .dat file.")
    dat_path1 = load_file("Please select [spin-down] .dat file")
    if not dat_path1 or not os.path.exists(dat_path1):
        print("Error! Spin-down file not selected or does not exist.")
        return

    print("Please click on a [spin-up] .dat file.")
    dat_path2 = load_file("Please select [spin-up] .dat file")
    if not dat_path2 or not os.path.exists(dat_path2):
        print("Error! Spin-up file not selected or does not exist.")
        return

    if dat_path1 == dat_path2:
        print("Error! Spin-down and spin-up files cannot be the same.")
        return

    # 转换为CSV
    csv_path1 = os.path.splitext(dat_path1)[0] + '_oxidation.csv'
    convert_success1 = convert_dat_to_csv_oxidation(dat_path1, csv_path1)

    csv_path2 = os.path.splitext(dat_path2)[0] + '_oxidation.csv'
    convert_success2 = convert_dat_to_csv_oxidation(dat_path2, csv_path2)

    if not (convert_success1 and convert_success2):
        print("Error! Failed to convert .dat files to .csv.")
        return

    # 读取数据
    data1 = load_csv_data(csv_path1)
    data2 = load_csv_data(csv_path2)

    if data1 is None or data2 is None:
        print("Error! Failed to load CSV data.")
        return

    # 选择多个轨道列
    selected_cols = select_orbit_columns(data1, data2)
    if selected_cols is None or not selected_cols:
        print("Error! No orbit columns selected.")
        return

    # 提取x值（所有轨道列共用同一x轴）
    x1 = data1.iloc[:, 0].values
    x2 = data2.iloc[:, 0].values

    # 检查x1和x2是否一致（能量轴应相同）
    if not np.allclose(x1, x2, atol=1e-6):
        print("Warning: x1 and x2 (energy axes) are not identical. Using x1 for calculations.")

    # 存储所有轨道列的结果（不包含总面积）
    all_results = {
        'file1_path': csv_path1,
        'file2_path': csv_path2,
        'x': x1,  # 统一使用x1作为能量轴
        'columns': [],
    }

    # 占据态判定阈值：某自旋通道在费米能级以下(x<0)的积分占该通道总积分的比例 > 50% 即为占据态；
    # 反之，费米能级以上(x>0)比例 > 50% 即为非占据态。两者互斥，恰好 50% 记为 ambiguous。
    OCCUPANCY_THRESHOLD = 0.50

    # 逐个处理选中的轨道列，计算正负区域的面积和形心
    for col in selected_cols:
        y1 = data1.iloc[:, col].values  # spin-down
        y2 = data2.iloc[:, col].values  # spin-up

        # 重要：spin-down 在常见 DOS 输出中可能以负值表示，这只是绘图约定，
        # 不能与 spin-up 直接相加，否则会发生自旋抵消并低估电子数。
        # 氧化态电子计数时应分别按绝对值处理两个自旋通道。
        y_down_abs = np.abs(y1)
        y_up_abs = np.abs(y2)

        # 计算占据面积（费米能级 x<0 段）与整段形心（作能级用）
        # 说明：每个自旋通道在调用前已 np.abs()，故两个通道用同一函数处理。
        def calculate_occupied_area_and_centroid(x, y):
            """
            返回：
            1. occupied_area    = ∫_{x<0, y>0} y dx —— 费米能级以下的占据积分（面积）
            2. unoccupied_area  = ∫_{x>0, y>0} y dx —— 费米能级以上的非占据积分（面积）
            3. total_area       = occupied_area + unoccupied_area —— 该通道总积分
            4. occupied_ratio   = occupied_area / total_area  —— 占据比例
            5. unoccupied_ratio = unoccupied_area / total_area —— 非占据比例
            6. centroid         = ∫ x·y dx / ∫ y dx —— 整段 y>0 区域形心，用作轨道能级
            7. state_class      = 'occupied' / 'unoccupied' / 'ambiguous'
                                  基于 50% 阈值：occupied_ratio > 50% → 占据态；
                                                unoccupied_ratio > 50% → 非占据态。
            """
            # 1. 费米能级以下(x<0)且 y>0 的占据面积
            mask_occupied = (x < 0) & (y > 0)
            occupied_area = trapezoid(
                y[mask_occupied],
                x[mask_occupied]
            ) if np.any(mask_occupied) else 0.0

            # 2. 费米能级以上(x>0)且 y>0 的非占据面积
            mask_unoccupied = (x > 0) & (y > 0)
            unoccupied_area = trapezoid(
                y[mask_unoccupied],
                x[mask_unoccupied]
            ) if np.any(mask_unoccupied) else 0.0

            # 3. 总面积与占据/非占据比例
            total_area = occupied_area + unoccupied_area
            if total_area > 0:
                occupied_ratio = occupied_area / total_area
                unoccupied_ratio = unoccupied_area / total_area
            else:
                occupied_ratio = 0.0
                unoccupied_ratio = 0.0

            # 4. 基于 50% 阈值的占据态/非占据态分类
            if occupied_ratio > OCCUPANCY_THRESHOLD:
                state_class = 'occupied'
            elif unoccupied_ratio > OCCUPANCY_THRESHOLD:
                state_class = 'unoccupied'
            else:
                state_class = 'ambiguous'

            # 5. 整段 y>0 区域的形心（用作能级，与是否计入电子数无关）
            mask_pos_y = y > 0
            centroid = None
            if np.any(mask_pos_y):
                x_pos = x[mask_pos_y]
                y_pos = y[mask_pos_y]
                area_pos_y = trapezoid(y_pos, x_pos)
                if area_pos_y > 0:
                    numerator = trapezoid(x_pos * y_pos, x_pos)
                    centroid = round(numerator / area_pos_y, 2)

            return (occupied_area, unoccupied_area, total_area,
                    occupied_ratio, unoccupied_ratio, centroid, state_class)

        # 分别计算两个自旋通道，避免 spin-up 与 spin-down 直接相加后相互抵消。
        #   *_pos -> spin-up；*_neg -> spin-down
        #   每个通道返回：占据积分 / 非占据积分 / 总积分 / 占据比例 / 非占据比例 / 形心(能级) / 分类
        (occ_up, unocc_up, total_up, ratio_occ_up, ratio_unocc_up,
         centroid_up, class_up) = calculate_occupied_area_and_centroid(x1, y_up_abs)
        (occ_down, unocc_down, total_down, ratio_occ_down, ratio_unocc_down,
         centroid_down, class_down) = calculate_occupied_area_and_centroid(x1, y_down_abs)

        # 存储该轨道的占据/非占据积分、比例、分类与能级（形心）
        all_results['columns'].append({
            'column': col,
            'name': ORBITAL_MAP.get(col, f'Column {col}'),
            'y1': y1,
            'y2': y2,
            # 自旋向上（spin-up）
            'area_pos': occ_up,               # 占据积分（x<0 段 |y| 积分）
            'unocc_area_pos': unocc_up,       # 非占据积分（x>0 段 |y| 积分）
            'total_int_pos': total_up,        # 总积分
            'ratio_occ_pos': ratio_occ_up,    # 占据比例（0~1）
            'ratio_unocc_pos': ratio_unocc_up,# 非占据比例（0~1）
            'class_pos': class_up,            # occupied / unoccupied / ambiguous
            # 自旋向下（spin-down）
            'area_neg': occ_down,             # 占据积分（x<0 段 |y| 积分）
            'unocc_area_neg': unocc_down,     # 非占据积分（x>0 段 |y| 积分）
            'total_int_neg': total_down,      # 总积分
            'ratio_occ_neg': ratio_occ_down,  # 占据比例（0~1）
            'ratio_unocc_neg': ratio_unocc_down, # 非占据比例（0~1）
            'class_neg': class_down,          # occupied / unoccupied / ambiguous
            # 能级（整段形心）
            'centroid_pos': centroid_up,      # 自旋向上整段形心（作能级用）
            'centroid_neg': centroid_down,    # 自旋向下整段形心（作能级用）
            'has_positive': centroid_up is not None,   # 是否有自旋向上形心
            'has_negative': centroid_down is not None, # 是否有自旋向下形心
        })

    # 打印每个轨道的占据/非占据积分、比例、占据态分类与形心结果
    all_results['grand_total'] = 0
    for result in all_results['columns']:
        name = result['name']
        # 格式化形心输出（保留2位小数，无数据时显示"None"）
        centroid_pos = f"{result['centroid_pos']:.2f}" if result['centroid_pos'] is not None else "None"
        centroid_neg = f"{result['centroid_neg']:.2f}" if result['centroid_neg'] is not None else "None"

        # 占据态判定（50% 阈值）：仅分类为 occupied 的自旋通道的占据积分计入电子数。
        # 非占据态（费米能级以上积分占比 > 50%）的通道整体视为空态，其少量
        # 费米面以下的尾部积分不计入电子数；ambiguous（恰为50%或无数据）同样排除并提示。
        electron_pos = result['area_pos'] if result['class_pos'] == 'occupied' else 0.0
        electron_neg = result['area_neg'] if result['class_neg'] == 'occupied' else 0.0
        result['electron_pos'] = electron_pos
        result['electron_neg'] = electron_neg

        # 电子计数：只累加被判定为占据态的两个自旋通道的占据积分。
        result['total_area'] = electron_pos + electron_neg
        all_results['grand_total'] += result['total_area']

        # ---- 整峰归属（把每个自旋通道"整段积分"按占据/非占据二选一归类）----
        # 离散能级视角：一个能级要么填满、要么全空。
        #   判为 occupied   -> 整段积分(含费米面以上部分)全部计入 '占据态电子'
        #   判为 unoccupied -> 整段积分(含费米面以下部分)全部计入 '非占据态电子'
        #   ambiguous       -> 两个桶都不计入（见汇总 Note）
        result['occstate_pos'] = (result['total_int_pos']
                                  if result['class_pos'] == 'occupied' else 0.0)
        result['unoccstate_pos'] = (result['total_int_pos']
                                    if result['class_pos'] == 'unoccupied' else 0.0)
        result['occstate_neg'] = (result['total_int_neg']
                                  if result['class_neg'] == 'occupied' else 0.0)
        result['unoccstate_neg'] = (result['total_int_neg']
                                    if result['class_neg'] == 'unoccupied' else 0.0)

        total_area = f"{result['total_area']:.2f}"
        print(f"\nThe result of {name}:")
        # 自旋向上：占据/非占据积分大小与比例、分类、能级
        print(f"[Spin-up]: Occupied integral = {result['area_pos']:.2f} "
              f"({result['ratio_occ_pos']*100:.2f}%), "
              f"Unoccupied integral = {result['unocc_area_pos']:.2f} "
              f"({result['ratio_unocc_pos']*100:.2f}%), "
              f"Total = {result['total_int_pos']:.2f}.")
        print(f"[Spin-up]: State = {result['class_pos']} "
              f"(threshold: occupied ratio > {OCCUPANCY_THRESHOLD*100:.0f}%).")
        # 整峰归属：占据态通道整段计入占据态电子，非占据态通道整段计入非占据态电子
        print(f"[Spin-up]: e- in occupied state = {result['occstate_pos']:.2f} | "
              f"e- in unoccupied state = {result['unoccstate_pos']:.2f}")
        print(f"[Spin-up]: Energy-level = {centroid_pos} eV.")
        # 自旋向下：占据/非占据积分大小与比例、分类、能级
        print(f"[Spin-down]: Occupied integral = {result['area_neg']:.2f} "
              f"({result['ratio_occ_neg']*100:.2f}%), "
              f"Unoccupied integral = {result['unocc_area_neg']:.2f} "
              f"({result['ratio_unocc_neg']*100:.2f}%), "
              f"Total = {result['total_int_neg']:.2f}.")
        print(f"[Spin-down]: State = {result['class_neg']} "
              f"(threshold: occupied ratio > {OCCUPANCY_THRESHOLD*100:.0f}%).")
        print(f"[Spin-down]: e- in occupied state = {result['occstate_neg']:.2f} | "
              f"e- in unoccupied state = {result['unoccstate_neg']:.2f}")
        print(f"[Spin-down]: Energy-level = {centroid_neg} eV.")
        # 被排除的通道给出明确提示，避免电子数被悄悄低估
        if result['class_pos'] != 'occupied' and result['area_pos'] > 0:
            print(f"[Spin-up]: Excluded from electron count "
                  f"({result['class_pos']}: unoccupied ratio = "
                  f"{result['ratio_unocc_pos']*100:.2f}% > {OCCUPANCY_THRESHOLD*100:.0f}%).")
        if result['class_neg'] != 'occupied' and result['area_neg'] > 0:
            print(f"[Spin-down]: Excluded from electron count "
                  f"({result['class_neg']}: unoccupied ratio = "
                  f"{result['ratio_unocc_neg']*100:.2f}% > {OCCUPANCY_THRESHOLD*100:.0f}%).")
        print(f"The number of electrons of {name} = {total_area} "
              f"(spin-up {electron_pos:.2f} + spin-down {electron_neg:.2f}).")
        print(f"Whole-orbital assignment of {name}: "
              f"occupied state {result['occstate_pos'] + result['occstate_neg']:.2f} "
              f"| unoccupied state {result['unoccstate_pos'] + result['unoccstate_neg']:.2f}")

    grand_total = f"{all_results['grand_total']:.2f}"
    print(f"\nThe number of electrons of these orbitals = {grand_total}.")

    # 全局整峰归属汇总：占据态 / 非占据态 各分到多少电子
    occ_state_total = sum(r['occstate_pos'] + r['occstate_neg'] for r in all_results['columns'])
    unocc_state_total = sum(r['unoccstate_pos'] + r['unoccstate_neg'] for r in all_results['columns'])
    print(f"[Whole-orbital assignment] total e- in occupied states   = {occ_state_total:.2f}")
    print(f"[Whole-orbital assignment] total e- in unoccupied states = {unocc_state_total:.2f}")
    assigned = occ_state_total + unocc_state_total
    all_int = sum(r['total_int_pos'] + r['total_int_neg'] for r in all_results['columns'])
    if abs(assigned - all_int) > 1e-9:
        print(f"[Whole-orbital assignment] Note: {all_int - assigned:.2f} e- are in "
              f"ambiguous (exactly ~50/50) channels and are NOT counted in either bucket.")

    # 两种口径电子数并列对照：▷旧口径 = 费米面下积分求和（50%规则过滤 / 不过滤两种）
    #                     ▷新口径 = 整峰归属（每个通道整段归入占据或未占据态）
    raw_occupied_total = sum(r['area_pos'] + r['area_neg'] for r in all_results['columns'])
    print(f"\n[Electron count comparison, two counting bases]")
    print(f"  [A] old base, 50% rule filtered below-EF integrals     = {all_results['grand_total']:.4f}")
    print(f"  [B] old base, all below-EF integrals (no threshold)    = {raw_occupied_total:.4f}")
    print(f"  [C] new base, e- assigned to occupied states (whole)   = {occ_state_total:.4f}")
    print(f"  [D] new base, e- assigned to unoccupied states (whole) = {unocc_state_total:.4f}")

    # 询问用户基态电子数并计算氧化数
    while True:
        try:
            electron_input = input("\nPlease input the [number of valence electrons] in the ground state：")
            base_electrons = float(electron_input)
            if base_electrons > 0:
                break
            else:
                print("Incorrect input!")
        except ValueError:
            print("Incorrect input!")

    # 计算氧化数
    oxidation_state = base_electrons - all_results['grand_total']

    # 格式化输出氧化数结果
    formatted_2dp = format_oxidation_number(oxidation_state, is_integer=False)
    formatted_int = format_oxidation_number(oxidation_state, is_integer=True)

    print(f"\nThe [oxidation number]: {formatted_2dp}")
    print(f"The [oxidation number] after rounding: {formatted_int}")

    # 计算各轨道总面积与总合计的百分比
    if all_results['grand_total'] == 0:
        print("The final total area is zero!")
        # 即便没有自旋通道被判为占据态，也弹出对话框：此时氧化数 = 价电子数 - 0
        # raw_occupied_total 仍可能是 >0 的（各通道费米面下的尾部积分之和），作为口径 [B] 对照
        raw_occupied_total = sum(r['area_pos'] + r['area_neg'] for r in all_results['columns'])
        show_area_summary_dialog(all_results, OCCUPANCY_THRESHOLD,
                                 base_electrons, raw_occupied_total)
        return

    print("\nThe [proportion] of each orbital integral to the total.")
    for result in all_results['columns']:
        ratio = (result['total_area'] / all_results['grand_total']) * 100
        result['ratio'] = ratio
        print(f"{result['name']}: {ratio:.2f}%")

    # 循环进行比例阈值判断
    while True:
        try:
            threshold_input = input(
                "\nPlease input a desired [proportional threshold].\nOr input [y] to end.\n：").strip().lower()
            if threshold_input == 'y':
                break
            threshold = float(threshold_input.replace('%', ''))
            if threshold > 0:
                has_matching = False
                for result in all_results['columns']:
                    if result['ratio'] >= threshold:
                        print(f"The electron may belong to {result['name']}: {result['ratio']:.2f}%")
                        has_matching = True
                if not has_matching:
                    print(f"No tracks exceed the {threshold}% threshold!")
            else:
                print("Incorrect input!")
        except ValueError:
            print("Incorrect input!")

    # 弹出对话框显示各轨道的积分大小、占比、占据态分类与氧化态
    # raw_occupied_total：不经 50% 阈值过滤的“全部费米面下积分”之和，作为氧化数口径 [B] 的对照
    raw_occupied_total = sum(r['area_pos'] + r['area_neg'] for r in all_results['columns'])
    show_area_summary_dialog(all_results, OCCUPANCY_THRESHOLD,
                             base_electrons, raw_occupied_total)

    # 改为启用Matplotlib内置mathtext：
    plt.rcParams.update({
        "mathtext.fontset": "cm",  # 使用Computer Modern字体（接近LaTeX风格）
        "font.family": "serif",
    })

    # ======================== 能级计算结果打印 ========================
    # 准备形心数据（与绘图用数据一致）
    centroid_data = []
    for result in all_results['columns']:
        centroid_data.append({
            'name': result['name'],
            'centroid_pos': result['centroid_pos'],
            'centroid_neg': result['centroid_neg']
        })

    # 打印能级计算结果表格
    print("\nThe result of Energy-level calculation.")
    print(f"{'Orbital':<10} | {'Spin-up(eV)':<18} | Spin-down(eV)")
    for data in centroid_data:
        pos = f"{data['centroid_pos']:.2f}" if data['centroid_pos'] is not None else "None"
        neg = f"{data['centroid_neg']:.2f}" if data['centroid_neg'] is not None else "None"
        print(f"{data['name']:<10} | {pos:<18} | {neg}")

    # ======================== 能级图绘制========================
    # 画布加宽：右侧留出一整条竖排图例的位置
    fig, ax = plt.subplots(figsize=(11, 7))

    # 自旋分区与线段参数
    line_center_pos = 1.5  # 自旋向上 → 左侧中心
    line_center_neg = 2.5  # 自旋向下 → 右侧中心
    line_length = 0.5
    line_start_pos = line_center_pos - line_length / 2
    line_end_pos = line_center_pos + line_length / 2
    line_start_neg = line_center_neg - line_length / 2
    line_end_neg = line_center_neg + line_length / 2

    # 分离并排序自旋轨道（按形心Y值从高到低），同时携带占据态分类与费米面下积分
    #   state_class : 按 50% 规则判出的分类（口径 [A]）
    #   area_below  : 费米能级以下的占据积分（口径 [B]：>0 即画电子箭头）
    pos_orbits = []
    neg_orbits = []
    for i, result in enumerate(all_results['columns']):
        name = result['name']
        # 自旋向上轨道
        if result['has_positive']:
            pos_orbits.append({
                'name': name,
                'centroid': result['centroid_pos'],
                'color_index': (i * 3) % len(PEAK_COLORS),
                'state_class': result['class_pos'],
                'area_below': result['area_pos'],
            })
        # 自旋向下轨道
        if result['has_negative']:
            neg_orbits.append({
                'name': name,
                'centroid': result['centroid_neg'],
                'color_index': (i * 3) % len(PEAK_COLORS),
                'state_class': result['class_neg'],
                'area_below': result['area_neg'],
            })

    # 按形心Y值从高到低排序
    pos_orbits_sorted = sorted(pos_orbits, key=lambda x: x['centroid'], reverse=True)
    neg_orbits_sorted = sorted(neg_orbits, key=lambda x: x['centroid'], reverse=True)

    # 初始化图例
    legend_handles = []
    legend_labels = []
    for i, result in enumerate(all_results['columns']):
        color_patch = plt.Rectangle((0, 0), 1, 1, color=PEAK_COLORS[(i * 3) % len(PEAK_COLORS)], alpha=0.6)
        legend_handles.append(color_patch)
        # 图例同时标注能级（形心）与占据比例/占据态分类
        if result['has_positive']:
            pos_text = (f"up: {result['centroid_pos']:.2f} "
                        f"[{result['class_pos']}, occ {result['ratio_occ_pos']*100:.1f}%]")
        else:
            pos_text = "up: None"
        if result['has_negative']:
            neg_text = (f"down: {result['centroid_neg']:.2f} "
                        f"[{result['class_neg']}, occ {result['ratio_occ_neg']*100:.1f}%]")
        else:
            neg_text = "down: None"

        # 【替换此处】LaTeX格式的轨道名
        latex_legend_name = ORBITAL_LATEX.get(result['name'], result['name'])
        # 三行结构：轨道名 / up / down —— 单条更窄，两列排布不会超出画布
        legend_labels.append(f"{latex_legend_name}\n{pos_text}\n{neg_text}")

    # 坐标轴范围所需的所有形心
    all_centroids = []
    if pos_orbits_sorted:
        all_centroids.extend([o['centroid'] for o in pos_orbits_sorted])
    if neg_orbits_sorted:
        all_centroids.extend([o['centroid'] for o in neg_orbits_sorted])

    # ---- 重绘函数：根据占据口径 [A]/[B] 决定哪些轨道画电子箭头 ----
    # [A] mode='A'：仅 state_class == 'occupied' 的通道画箭头（50% 规则过滤后）
    # [B] mode='B'：只要费米面下积分 area_below > 0 就画箭头（全部占据积分，无阈值剔除）
    def _is_occupied(orbit, mode):
        if mode == 'A':
            return orbit.get('state_class') == 'occupied'
        else:  # 'B'
            return orbit.get('area_below', 0.0) > 0.0

    def _draw_arrows(ax, mode):
        """在已画好能级线段与轨道名的 ax 上补画电子箭头。"""
        for idx, orbit in enumerate(pos_orbits_sorted):
            if not _is_occupied(orbit, mode):
                continue
            color = PEAK_COLORS[orbit['color_index']]
            rc = round(orbit['centroid'], 2)
            offset = -0.1 if idx % 2 == 1 else 0.1
            axl = line_center_pos + offset
            ahw, ahl = 0.03, 0.05
            asw, asl = 0.01, 0.12
            tot = asl + ahl
            ax.arrow(axl, rc - tot / 2, 0, tot,
                     head_width=ahw, head_length=ahl, fc=color, ec=color,
                     width=asw, length_includes_head=True, alpha=0.8)
        for idx, orbit in enumerate(neg_orbits_sorted):
            if not _is_occupied(orbit, mode):
                continue
            color = PEAK_COLORS[orbit['color_index']]
            rc = round(orbit['centroid'], 2)
            offset = -0.1 if idx % 2 == 1 else 0.1
            axl = line_center_neg + offset
            ahw, ahl = 0.03, 0.05
            asw, asl = 0.01, 0.12
            tot = asl + ahl
            ax.arrow(axl, rc + tot / 2, 0, -tot,
                     head_width=ahw, head_length=ahl, fc=color, ec=color,
                     width=asw, length_includes_head=True, alpha=0.8)

    def redraw(mode):
        """清空 ax 重画全部静态元素 + 指定口径的箭头 + 标题标注当前模式。"""
        ax.clear()
        # 自旋向上：能级线段 + 轨道名
        for orbit in pos_orbits_sorted:
            color = PEAK_COLORS[orbit['color_index']]
            rc = round(orbit['centroid'], 2)
            ax.plot([line_start_pos, line_end_pos], [rc, rc], color=color, linewidth=2, alpha=0.8)
            ax.text(line_end_pos + 0.1, rc, ORBITAL_LATEX.get(orbit['name'], orbit['name']),
                    color=color, fontsize=13, va='center', ha='left', usetex=False)
        # 自旋向下：能级线段 + 轨道名
        for orbit in neg_orbits_sorted:
            color = PEAK_COLORS[orbit['color_index']]
            rc = round(orbit['centroid'], 2)
            ax.plot([line_start_neg, line_end_neg], [rc, rc], color=color, linewidth=2, alpha=0.8)
            ax.text(line_end_neg + 0.1, rc, ORBITAL_LATEX.get(orbit['name'], orbit['name']),
                    color=color, fontsize=13, va='center', ha='left', usetex=False)
        # 电子箭头（按当前口径）
        _draw_arrows(ax, mode)
        # 费米能级横线
        ax.axhline(y=0, color='black', linestyle='-', linewidth=1.5)
        # 图例：坐标区右侧竖排单列（竖条状），不遮挡任何能级
        # 条目多时自动缩小字号/改双列，避免竖条超出画布被裁掉
        ef_handle = plt.Line2D([0], [0], color='black', linestyle='-', linewidth=1.5, label='$E_f$')
        _n_entries = len(legend_labels) + 1
        if _n_entries <= 6:
            _fs, _nc = 8, 1
        elif _n_entries <= 9:
            _fs, _nc = 7, 1
        elif _n_entries <= 12:
            _fs, _nc = 6, 1
        else:
            _fs, _nc = 6, 2
        leg = ax.legend(legend_handles + [ef_handle], legend_labels + ['$E_f$'],
                        loc='upper left', bbox_to_anchor=(1.01, 1.0),
                        ncols=_nc, fontsize=_fs, framealpha=0.9,
                        borderaxespad=0.0, labelspacing=0.9, handletextpad=0.6)
        try:
            leg.set_draggable(True)   # 仍可用鼠标把图例拖到任意空白处
        except Exception:
            pass
        ax.set_xlabel('Orbital', fontsize=10)
        ax.set_ylabel('Energy-level (eV)', fontsize=10)
        mode_desc = ('[A] 50% rule' if mode == 'A' else '[B] all below-EF integrals')
        ax.set_title(f'Energy-level Diagram   (occupancy: {mode_desc})', fontsize=12, pad=15)
        ax.grid(True, linestyle='--', alpha=0.7)
        if all_centroids:
            ax.set_xlim(0, 4)
            ax.set_ylim(min(all_centroids) - 0.5, max(all_centroids) + 0.5)
        ax.set_xticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
        fig.canvas.draw_idle()

    # 先用默认口径 [A] 绘制一次
    redraw('A')

    # ---- A/B 切换按钮（放在图窗右上角）----
    # ---- A/B 切换按钮（放在图窗右上角）----
    # 右侧留出 ~30% 宽度给竖排图例；底部恢复常规边距（图例已不占下方空间）
    fig.subplots_adjust(top=0.90, bottom=0.10, left=0.08, right=0.70)
    try:
        from matplotlib.widgets import Button
        btn_ax = fig.add_axes([0.82, 0.92, 0.16, 0.05])  # [left, bottom, width, height]
        btn = Button(btn_ax, 'Switch: A / B')
        current = {'mode': 'A'}

        def on_switch(event):
            new_mode = 'B' if current['mode'] == 'A' else 'A'
            current['mode'] = new_mode
            redraw(new_mode)

        btn.on_clicked(on_switch)
    except Exception:
        # 极少数后端不支持 widgets 时静默跳过，能级图仍可正常显示（固定 [A]）
        pass

    plt.show()
     # ======================== 能级图绘制结束 ========================

# ======================== 主程序入口 ========================
if __name__ == "__main__":
    print(
        "DOS_CUT is a program for PDOS peak splitting and for analysis of oxidation number.\n"
        "The current program update is [Sep. 2026].\n"
        "Developed by Zhu Chen and Zhou Qinglong (Changzhou University).\n"
        "AI tools were used to assist with code refinement, UI optimization, and documentation. "
        "The core scientific logic and calculation methods were designed and verified by the authors.\n"
        "Please read the DOS_CUT manual before use.\n"
        "It would be a great honor if this work helps you."
    )
    
    # 主操作选择
    while True:
        operation_choice = input("Please enter the corresponding number to select the desired operation.\npeak-splitting == 1\noxidation number analysis == 2\n:")
        if operation_choice in ["1", "2"]:
            break
        else:
            print("Incorrect input!")
    
    # 根据选择执行相应操作
    if operation_choice == "1":
        # 处理DW文件
        dw_result = main_dw()
        if dw_result is None:
            exit()
        
        # 处理UP文件
        up_result = main_up()
        if up_result is None:
            exit()

        # 绘制合并图形
        print("Final graph of the [combined] file is shown.")
        plot_combined_graph(
            dw_result['x'], dw_result['y'], 
            dw_result['zero_points'], dw_result['special_points'],
            up_result['x'], up_result['y'],
            up_result['zero_points'], up_result['special_points'],
            area_threshold_dw=dw_result['area_threshold'],
            area_threshold_up=up_result['area_threshold']
        )

        # 关闭程序循环
        while True:
            close_input = input("Whether to close the program? [y/n]\n:").strip().lower()
            if close_input == "y":
                print("Thank you for using the program.\nHave a happy life!")
                break
            elif close_input == "n":
                # 显示操作选择
                while True:
                    new_operation_choice = input("Please enter the corresponding number to select the desired operation.\npeak-splitting == 1\noxidation number analysis == 2\n:")
                    if new_operation_choice in ["1", "2"]:
                        break
                    else:
                        print("Incorrect input!")
                
                if new_operation_choice == "1":
                    dw_result = main_dw()
                    up_result = main_up()
                    plot_combined_graph(
                        dw_result['x'], dw_result['y'], 
                        dw_result['zero_points'], dw_result['special_points'],
                        up_result['x'], up_result['y'],
                        up_result['zero_points'], up_result['special_points'],
                        area_threshold_dw=dw_result['area_threshold'],
                        area_threshold_up=up_result['area_threshold']
                    )
                else:
                    main_oxidation_state()
            else:
                print("Incorrect input!")
    else:
        # 执行氧化态分析
        main_oxidation_state()
        
        # 氧化态分析完成后询问是否继续
        while True:
            close_input = input("Whether to close the program? [y/n]\n:").strip().lower()
            if close_input == "y":
                print("Thank you for using the program.\nHave a happy life!")
                break
            elif close_input == "n":
                # 显示操作选择
                while True:
                    new_operation_choice = input("Please enter the corresponding number to select the desired operation.\npeak-splitting == 1\noxidation number analysis == 2\n:")
                    if new_operation_choice in ["1", "2"]:
                        break
                    else:
                        print("Incorrect input!")
                
                if new_operation_choice == "1":
                    dw_result = main_dw()
                    up_result = main_up()
                    plot_combined_graph(
                        dw_result['x'], dw_result['y'], 
                        dw_result['zero_points'], dw_result['special_points'],
                        up_result['x'], up_result['y'],
                        up_result['zero_points'], up_result['special_points'],
                        area_threshold_dw=dw_result['area_threshold'],
                        area_threshold_up=up_result['area_threshold']
                    )
                else:
                    main_oxidation_state()
            else:
                print("Incorrect input!")
