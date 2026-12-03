from __future__ import print_function, division
import csv
import json
import math
import os
import datetime
import sys

"""
Pipeline:
  1. Load original train.csv → build {TRIP_ID: true_duration} map (15s intervals).
  2. For each trip in the polluted CSV:
       - Resample the degraded polyline at 0.3 km intervals.
       - Assign label from the ground-truth map (not from the polluted path).
       - Split by timestamp: train (<Apr 2014), eval (Apr), test (May+).
       - Zero out dist_gap/time_gap for eval/test.
  3. Save chunked JSONL files to output_dir/ and update config.json.
"""

csv.field_size_limit(10**8)

TEST_DATA_START = datetime.datetime(2014, 5, 1)  
EVAL_DATA_START = datetime.datetime(2014, 4, 1)

def geo_distance(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(float, [lon1, lat1, lon2, lat2])
    lon1, lat1, lon2, lat2 = map(math.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = math.sin(dlat / 2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2)**2
    return 6371.0 * 2 * math.asin(math.sqrt(a))

def resample_path(polyline, step_km=0.3):
    if len(polyline) < 2: return [], [], [], []
    cum_dist = [0.0]
    for i in range(1, len(polyline)):
        d = geo_distance(polyline[i-1][0], polyline[i-1][1], polyline[i][0], polyline[i][1])
        cum_dist.append(cum_dist[-1] + d)
    total_dist = cum_dist[-1]
    if total_dist <= 0.0: return [], [], [], []
    targets = [0.0]
    d = step_km
    while d < total_dist:
        targets.append(d)
        d += step_km
    if targets[-1] < total_dist: targets.append(total_dist)
    new_lngs, new_lats, new_dist_gap, new_time_gap = [], [], [], []
    seg_idx = 1
    for t in targets:
        while seg_idx < len(cum_dist) and cum_dist[seg_idx] < t - 1e-9:
            seg_idx += 1
        if seg_idx >= len(cum_dist): break
        seg_len = cum_dist[seg_idx] - cum_dist[seg_idx - 1]
        if seg_len < 1e-9: continue
        ratio = (t - cum_dist[seg_idx - 1]) / seg_len
        res_lng = polyline[seg_idx - 1][0] + ratio * (polyline[seg_idx][0] - polyline[seg_idx - 1][0])
        res_lat = polyline[seg_idx - 1][1] + ratio * (polyline[seg_idx][1] - polyline[seg_idx - 1][1])
        res_time = ((seg_idx - 1) * 15.0) + (ratio * 15.0)
        new_lngs.append(res_lng)
        new_lats.append(res_lat)
        new_dist_gap.append(t)
        new_time_gap.append(res_time)
    return new_lngs, new_lats, new_dist_gap, new_time_gap

def load_true_durations(train_csv_path):
    true_durations = {}
    with open(train_csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:    return true_durations

            polyline = json.loads(row['POLYLINE'])
            duration = (len(polyline) - 1) * 15.0
            true_durations[row['TRIP_ID']] = duration
    return true_durations

def process_polluted_data(polluted_csv, train_csv, output_dir, chunk_size=50000):
    if not os.path.exists(output_dir): os.makedirs(output_dir)
    
    true_durations = load_true_durations(train_csv)

    stats = {'dist_gap': [], 'time_gap': [], 'lngs': [], 'lats': [], 'dist': [], 'time': []}
    taxi_id_map, taxi_id_counter = {}, 0
    records = {'train': [], 'eval': [], 'test': []}
    chunk_idx = {'train': 0, 'eval': 0, 'test': 0}
    file_assignments = {'train': [], 'eval': [], 'test': []}

    with open(polluted_csv, 'r') as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            trip_id = row['TRIP_ID']
            polyline = json.loads(row['POLYLINE'])
            
            if trip_id not in true_durations: continue
            if len(polyline) < 2: continue 

            true_time = true_durations[trip_id]

            ts = int(row['TIMESTAMP'])
            dt = datetime.datetime.utcfromtimestamp(ts)
            split = 'test' if dt >= TEST_DATA_START else ('eval' if dt >= EVAL_DATA_START else 'train')

            lngs, lats, dist_gap, time_gap = resample_path(polyline, step_km=0.3)
            if len(lngs) < 5: continue 

            # Zero out cumulative gaps for eval/test: not available at inference time
            current_time_gap = time_gap if split == 'train' else [0.0] * len(lngs)
            current_dist_gap = dist_gap if split == 'train' else [0.0] * len(lngs)

            if row['TAXI_ID'] not in taxi_id_map:
                taxi_id_map[row['TAXI_ID']] = taxi_id_counter
                taxi_id_counter += 1

            record = {
                'driverID': taxi_id_map[row['TAXI_ID']],
                'dateID': dt.day,
                'weekID': dt.weekday(),
                'timeID': dt.hour * 60 + dt.minute,
                'dist': dist_gap[-1],
                'time': true_time,  # Ground-truth label from original dataset
                'lngs': lngs,
                'lats': lats,
                'states': [0] * len(lngs),
                'time_gap': current_time_gap,
                'dist_gap': current_dist_gap
            }
            
            records[split].append(record)

            if split == 'train':
                stats['lngs'].extend(lngs); stats['lats'].extend(lats)
                stats['dist'].append(record['dist']); stats['time'].append(record['time'])
                if len(dist_gap) > 1: stats['dist_gap'].extend(dist_gap[1:])
                if len(time_gap) > 1: stats['time_gap'].extend(time_gap[1:])

            if len(records[split]) >= chunk_size:
                fname = "{}_{:03d}".format(split, chunk_idx[split])
                save_chunk(records[split], output_dir, fname)
                file_assignments[split].append(fname)
                chunk_idx[split] += 1
                records[split] = []

    for split in ['train', 'eval', 'test']:
        if records[split]:
            fname = "{}_{:03d}".format(split, chunk_idx[split])
            save_chunk(records[split], output_dir, fname)
            file_assignments[split].append(fname)
    
    update_config(stats, file_assignments)

def save_chunk(records_list, output_dir, name):
    with open(os.path.join(output_dir, name), 'w') as f:
        for r in records_list: f.write(json.dumps(r) + '\n')

def update_config(stats, assignments):
    def get_ms(arr):
        m = sum(arr)/len(arr) if arr else 0
        v = sum((x-m)**2 for x in arr)/len(arr) if arr else 1
        return m, math.sqrt(v)
    try:
        with open('config.json', 'r') as f: config = json.load(f)
    except FileNotFoundError: config = {}
    for key in ['lngs', 'lats', 'dist', 'time', 'dist_gap', 'time_gap']:
        m, s = get_ms(stats[key])
        config[key + '_mean'], config[key + '_std'] = m, s
    config['train_set'], config['eval_set'], config['test_set'] = assignments['train'], assignments['eval'], assignments['test']
    with open('config.json', 'w') as f: json.dump(config, f, indent=4)

if __name__ == '__main__':
    process_polluted_data(
        polluted_csv='archive/completude/completude_0.7.csv', 
        train_csv='archive/train.csv', 
        output_dir='data_polluted_70'
    )