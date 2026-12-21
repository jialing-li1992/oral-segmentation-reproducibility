#!/usr/bin/env python3
"""只读核实 OralTriD 的官方图像与 LabelMe，输出 A3 清单和可复核证据。"""
from __future__ import annotations
import argparse
import base64
from collections import Counter, defaultdict
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CANONICAL_FIELDS = ['image_path','annotation_path','class_folder','sha256','duplicate_cluster_id','exact_duplicate','cross_label_duplicate','num_polygons','pair_status']
PAIR_FIELDS = ['image_path','annotation_path','class_folder','imagePath_raw','imagePath_basename_found_in_release','same_stem_candidate_count','image_sha256','image_rgb_sha256','image_width','image_height','json_width','json_height','json_dimensions_match_image','embedded_present','embedded_sha256','embedded_rgb_sha256','embedded_width','embedded_height','embedded_dimensions_match_image','embedded_bytes_identical','embedded_rgb_pixels_identical','rgb_mean_absolute_error','rgb_max_absolute_error','different_pixel_fraction','psnr_db','embedded_exact_pixel_match_released_paths','num_polygons','polygon_coordinate_bounds_valid','shape_types','shape_labels','pair_status']
COMPARISON_FIELDS = ['duplicate_cluster_id','image_sha256','image_a_path','image_b_path','annotation_a_path','annotation_b_path','class_folder_a','class_folder_b','cross_label_duplicate','num_polygons_a','num_polygons_b','polygon_counts_equal','vertex_counts_a','vertex_counts_b','polygon_coordinates_ordered_equal','polygon_coordinates_geometry_equal','shape_labels_a','shape_labels_b','image_width_a','image_height_a','image_width_b','image_height_b','json_width_a','json_height_a','json_width_b','json_height_b','image_dimensions_equal','json_dimensions_equal','binary_union_mask_equal','mask_sha256_a','mask_sha256_b','mask_area_a','mask_area_b','mask_intersection_pixels','mask_union_pixels','mask_xor_pixels','mask_iou','embedded_rgb_pixels_equal']


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pixel_sha(image: Image.Image) -> str:
    # 尺寸和通道作为摘要域，避免相同字节排列但几何不同的歧义。
    return sha(f'RGB:{image.width}x{image.height}:'.encode() + image.tobytes())


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ('true' if value else 'false') if isinstance(value, bool) else value for key, value in row.items() if key in fields})


def dump(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def polygons(data: dict) -> list[dict]:
    return [shape for shape in data.get('shapes',[]) if shape.get('shape_type','polygon') == 'polygon']


def canonical_ring(points: list) -> tuple:
    # 仅消除首点、方向、重复闭合点差异；不四舍五入，也不容差吸附。
    ring = tuple(tuple(point) for point in points)
    if len(ring)>1 and ring[0] == ring[-1]:
        ring = ring[:-1]
    if not ring:
        return ring
    choices=[]
    for sequence in (ring,tuple(reversed(ring))):
        choices.extend(sequence[i:]+sequence[:i] for i in range(len(sequence)))
    return min(choices)


def geometry(data: dict) -> tuple:
    return tuple(sorted(canonical_ring(shape['points']) for shape in polygons(data)))


def raster(data: dict) -> np.ndarray:
    # 原始 JSON 坐标、原始画布尺寸；Pillow 多边形填充并集，忽略疾病标签。
    mask=Image.new('L',(int(data['imageWidth']),int(data['imageHeight'])),0)
    drawer=ImageDraw.Draw(mask)
    for shape in polygons(data):
        drawer.polygon([tuple(point) for point in shape['points']],fill=1)
    return np.asarray(mask,dtype=np.uint8)


def run(source: Path, out: Path) -> None:
    source=source.resolve();out=out.resolve()
    root=source/'extracted'/'oraltrid'
    json_paths=sorted(root.rglob('*.json'))
    image_paths=sorted(p for p in root.rglob('*') if p.is_file() and p.parent.name=='Images' and p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.tif','.tiff'})
    if not json_paths or not image_paths:
        raise RuntimeError('No local OralTriD inputs found')
    for name in ['tables','evidence']:
        (out/name).mkdir(parents=True,exist_ok=True)
    by_same_stem=defaultdict(list);by_basename=defaultdict(list)
    for path in image_paths:
        by_same_stem[(path.parent.parent.name,path.stem)].append(path)
        by_basename[path.name.casefold()].append(path)
    rows=[];pair_rows=[];annotations={};image_info={};image_hash_groups=defaultdict(list);rgb_index=defaultdict(list)
    for image_index,path in enumerate(image_paths,1):
        raw=path.read_bytes()
        with Image.open(io.BytesIO(raw)) as loaded:
            loaded.load();im=loaded.convert('RGB')
        info={'image_sha256':sha(raw),'image_rgb_sha256':pixel_sha(im),'image_width':im.width,'image_height':im.height,'class_folder':path.parent.parent.name}
        image_info[str(path)]=info;image_hash_groups[info['image_sha256']].append(str(path));rgb_index[info['image_rgb_sha256']].append(str(path))
        if image_index%100==0:
            print(f'Image inventory: {image_index}/{len(image_paths)}',flush=True)
    for index,path in enumerate(json_paths,1):
        data=json.loads(path.read_text(encoding='utf-8-sig'));class_folder=path.parent.parent.name
        candidates=by_same_stem[(class_folder,path.stem)]
        paired=candidates[0] if len(candidates)==1 else None
        info=image_info.get(str(paired),{})
        record={'image_path':str(paired) if paired else '', 'annotation_path':str(path),'class_folder':class_folder,'imagePath_raw':data.get('imagePath',''),'imagePath_basename_found_in_release':bool(by_basename.get(str(data.get('imagePath','')).replace('\\','/').split('/')[-1].casefold())), 'same_stem_candidate_count':len(candidates),**info,'json_width':data.get('imageWidth'),'json_height':data.get('imageHeight'),'num_polygons':len(polygons(data)),'shape_types':';'.join(sorted(set(s.get('shape_type','polygon') for s in data.get('shapes',[])))),'shape_labels':';'.join(sorted(set(s.get('label','') for s in data.get('shapes',[]))))}
        record['json_dimensions_match_image']=(info.get('image_width'),info.get('image_height'))==(data.get('imageWidth'),data.get('imageHeight'))
        record['polygon_coordinate_bounds_valid']=all(len(s.get('points',[]))>=3 and all(len(p)==2 and all(isinstance(v,(float,int)) and math.isfinite(v) for v in p) and 0<=p[0]<data['imageWidth'] and 0<=p[1]<data['imageHeight'] for p in s.get('points',[])) for s in polygons(data))
        record['embedded_present']=bool(data.get('imageData'))
        if paired:
            with Image.open(paired) as opened:
                opened.load();im=opened.convert('RGB')
            if record['embedded_present']:
                embedded_raw=base64.b64decode(data['imageData'],validate=True)
                with Image.open(io.BytesIO(embedded_raw)) as opened:
                    opened.load();embedded=opened.convert('RGB')
                record.update(embedded_sha256=sha(embedded_raw),embedded_rgb_sha256=pixel_sha(embedded),embedded_width=embedded.width,embedded_height=embedded.height,embedded_dimensions_match_image=embedded.size==im.size,embedded_bytes_identical=sha(embedded_raw)==info['image_sha256'],embedded_rgb_pixels_identical=pixel_sha(embedded)==info['image_rgb_sha256'])
                record['embedded_exact_pixel_match_released_paths']=';'.join(sorted(rgb_index.get(record['embedded_rgb_sha256'],[])))
                if embedded.size==im.size:
                    a=np.asarray(im,dtype=np.int16);b=np.asarray(embedded,dtype=np.int16);diff=np.abs(a-b)
                    mae=float(diff.mean());mse=float(np.mean(diff.astype(np.float64)**2))
                    record.update(rgb_mean_absolute_error=round(mae,9),rgb_max_absolute_error=int(diff.max()),different_pixel_fraction=round(float(np.any(diff,axis=2).mean()),9),psnr_db='inf' if mse==0 else round(10*math.log10(255**2/mse),9))
                if not record['json_dimensions_match_image'] or not record['embedded_dimensions_match_image']:
                    status='SAME_STEM_DIMENSION_CONFLICT'
                elif record['embedded_rgb_pixels_identical']:
                    status='PAIRED_STEM_DIMENSIONS_EMBEDDED_PIXELS_IDENTICAL'
                else:
                    status='PAIRED_STEM_DIMENSIONS_EMBEDDED_PIXELS_DIFFER'
            else:
                status='PAIRED_STEM_DIMENSIONS_NO_EMBEDDED_IMAGE' if record['json_dimensions_match_image'] else 'SAME_STEM_DIMENSION_CONFLICT'
            annotations[str(paired)]={'data':{k:v for k,v in data.items() if k!='imageData'},'path':str(path),'record':record}
        else:
            status='MISSING_SAME_STEM_IMAGE' if not candidates else 'AMBIGUOUS_SAME_STEM_IMAGES'
        record['pair_status']=status;pair_rows.append(record)
        group=image_hash_groups.get(info.get('image_sha256',''),[])
        rows.append({'image_path':record['image_path'],'annotation_path':str(path),'class_folder':class_folder,'sha256':info.get('image_sha256',''),'duplicate_cluster_id':'oraltrid_sha256_'+info['image_sha256'] if len(group)>1 else '', 'exact_duplicate':len(group)>1,'cross_label_duplicate':len({image_info[p]['class_folder'] for p in group})>1,'num_polygons':record['num_polygons'],'pair_status':status})
        if index%100==0:
            print(f'Annotation verification: {index}/{len(json_paths)}',flush=True)
    comparisons=[]
    for digest,paths in sorted(image_hash_groups.items()):
        if len(paths)<2:
            continue
        for a_path,b_path in itertools.combinations(sorted(paths),2):
            a=annotations[a_path];b=annotations[b_path];ad=a['data'];bd=b['data'];ar=a['record'];br=b['record'];pa=polygons(ad);pb=polygons(bd)
            am=raster(ad);bm=raster(bd)
            compatible=am.shape==bm.shape
            intersection=int(np.logical_and(am,bm).sum()) if compatible else None
            union=int(np.logical_or(am,bm).sum()) if compatible else None
            mask_equal=bool(np.array_equal(am,bm))
            ca=[s['points'] for s in pa];cb=[s['points'] for s in pb]
            row={'duplicate_cluster_id':'oraltrid_sha256_'+digest,'image_sha256':digest,'image_a_path':a_path,'image_b_path':b_path,'annotation_a_path':a['path'],'annotation_b_path':b['path'],'class_folder_a':ar['class_folder'],'class_folder_b':br['class_folder'],'cross_label_duplicate':ar['class_folder']!=br['class_folder'],'num_polygons_a':len(pa),'num_polygons_b':len(pb),'polygon_counts_equal':len(pa)==len(pb),'vertex_counts_a':json.dumps([len(s['points']) for s in pa]),'vertex_counts_b':json.dumps([len(s['points']) for s in pb]),'polygon_coordinates_ordered_equal':ca==cb,'polygon_coordinates_geometry_equal':geometry(ad)==geometry(bd),'shape_labels_a':ar['shape_labels'],'shape_labels_b':br['shape_labels'],'image_width_a':ar['image_width'],'image_height_a':ar['image_height'],'image_width_b':br['image_width'],'image_height_b':br['image_height'],'json_width_a':ad['imageWidth'],'json_height_a':ad['imageHeight'],'json_width_b':bd['imageWidth'],'json_height_b':bd['imageHeight'],'image_dimensions_equal':(ar['image_width'],ar['image_height'])==(br['image_width'],br['image_height']),'json_dimensions_equal':(ad['imageWidth'],ad['imageHeight'])==(bd['imageWidth'],bd['imageHeight']),'binary_union_mask_equal':mask_equal,'mask_sha256_a':sha(am.tobytes()),'mask_sha256_b':sha(bm.tobytes()),'mask_area_a':int(am.sum()),'mask_area_b':int(bm.sum()),'mask_intersection_pixels':intersection,'mask_union_pixels':union,'mask_xor_pixels':int(np.count_nonzero(am!=bm)) if compatible else None,'mask_iou':round(intersection/union,12) if union else None,'embedded_rgb_pixels_equal':ar.get('embedded_rgb_sha256')==br.get('embedded_rgb_sha256')}
            comparisons.append(row)
    write_csv(out/'tables'/'oraltrid_canonical.csv',CANONICAL_FIELDS,rows)
    write_csv(out/'evidence'/'oraltrid_pair_verification.csv',PAIR_FIELDS,pair_rows)
    write_csv(out/'tables'/'oraltrid_duplicate_annotation_comparison.csv',COMPARISON_FIELDS,comparisons)
    summarize_shapes(out, pair_rows)


def summarize_shapes(out: Path, pair_rows: list[dict]) -> dict:
    """明确区分 polygon 和开放折线，逐项保存越界坐标证据而不修复源标注。"""
    flagged=[];other_shape_count=0;all_shape_count=0
    for record in pair_rows:
        all_shape_count+=int(record['num_polygons'])
        if record['shape_types']=='polygon' and str(record['polygon_coordinate_bounds_valid']).lower()=='true':
            continue
        data=json.loads(Path(record['annotation_path']).read_text())
        for index,shape in enumerate(data.get('shapes',[])):
            kind=shape.get('shape_type','polygon');points=shape.get('points',[])
            bad=[point for point in points if not (0<=point[0]<data['imageWidth'] and 0<=point[1]<data['imageHeight'])]
            if kind!='polygon':
                other_shape_count+=1;all_shape_count+=1
            if kind!='polygon' or bad:
                flagged.append({'annotation_path':record['annotation_path'],'image_path':record['image_path'],'shape_index_zero_based':index,'shape_type':kind,'num_vertices':len(points),'json_width':data['imageWidth'],'json_height':data['imageHeight'],'x_min':min(p[0] for p in points),'x_max':max(p[0] for p in points),'y_min':min(p[1] for p in points),'y_max':max(p[1] for p in points),'num_vertices_outside':len(bad),'outside_vertices':json.dumps(bad,separators=(',',':')),'issue':'NON_POLYGON_SHAPE' if kind!='polygon' else 'POLYGON_VERTICES_OUTSIDE_CANVAS'})
    fields=['annotation_path','image_path','shape_index_zero_based','shape_type','num_vertices','json_width','json_height','x_min','x_max','y_min','y_max','num_vertices_outside','outside_vertices','issue']
    write_csv(out/'evidence'/'oraltrid_pair_shape_exceptions.csv',fields,flagged)
    return {'all_labelme_shapes':all_shape_count,'non_polygon_shapes':other_shape_count,'annotations_with_polygons':sum(int(r['num_polygons'])>0 for r in pair_rows),'shape_exception_rows':len(flagged),'shape_exceptions':[{'annotation_filename':Path(r['annotation_path']).name,'shape_index_zero_based':r['shape_index_zero_based'],'shape_type':r['shape_type'],'num_vertices':r['num_vertices'],'num_vertices_outside':r['num_vertices_outside'],'x_min':r['x_min'],'x_max':r['x_max'],'y_min':r['y_min'],'y_max':r['y_max'],'json_width':r['json_width'],'json_height':r['json_height']} for r in flagged]}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,default=Path(__file__).resolve().parents[2]/'A2_dataset_audit');parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]);args=parser.parse_args();run(args.source,args.output)
