from __future__ import annotations

from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from src.errors import ToolError


def render_image_view(
    *,
    mode: str,
    image_paths: list[Path],
    output_path: Path,
    parameters: dict[str, Any],
    result_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise ToolError("IMAGE_RENDER_DEPENDENCY_MISSING", "image.render 需要 Pillow") from exc
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = mode.lower()
    if mode == "roi_chart":
        canvas = _roi_chart(Image, ImageDraw, result_rows or [], parameters)
    else:
        if not image_paths:
            raise ToolError("IMAGE_RENDER_INPUT_MISSING", f"{mode} 需要影像输入")
        volumes = [_load_volume(path) for path in image_paths]
        arrays = [item["data"] for item in volumes]
        if mode in {"roi_crop", "label_overlay", "registered_overlay"} and len(arrays) < 2:
            raise ToolError("IMAGE_RENDER_INPUT_MISSING", f"{mode} 需要两个影像输入")
        if len(volumes) > 1 and mode in {"roi_crop", "label_overlay", "registered_overlay", "roi_value_map"}:
            if not np.allclose(volumes[0]["affine"], volumes[1]["affine"], rtol=0, atol=1e-3):
                raise ToolError("IMAGE_RENDER_SPACE_MISMATCH", "叠加影像 affine 不一致，不能声称处于同一空间")
        canvas = _volume_canvas(Image, arrays, mode, parameters, result_rows or [])
    canvas.save(output_path, format="PNG")
    return {
        "status": "PASS",
        "mode": mode,
        "output_path": str(output_path),
        "format": "PNG",
        "display": {
            "orientation": "canonical RAS; axial/coronal neurological L-R; sagittal P-A",
            "metric": parameters.get("metric"),
            "unit": parameters.get("unit"),
            "reference_mean": parameters.get("reference_mean"),
            "reference_region": parameters.get("reference_region"),
            "reference_profile": parameters.get("reference_profile"),
            "color_scale": _suvr_display_scale(arrays[0], parameters) if mode == "suvr_map" else None,
            "sources": [{
                "axis_codes": item["axis_codes"],
                "voxel_sizes_mm": item["voxel_sizes_mm"],
                "canonicalized": item["canonicalized"],
            } for item in volumes] if mode != "roi_chart" else [],
        },
    }


def _load_volume(path: Path) -> dict[str, Any]:
    try:
        source = nib.load(str(path))
        original_codes = tuple(str(value) for value in nib.aff2axcodes(source.affine))
        image = nib.as_closest_canonical(source)
        data = np.asarray(image.dataobj, dtype=np.float32)
    except Exception as exc:
        raise ToolError("IMAGE_RENDER_SOURCE_INVALID", f"无法读取影像 {path.name}: {exc}") from exc
    if data.ndim == 4:
        with np.errstate(invalid="ignore"):
            data = np.nanmean(data, axis=3)
    if data.ndim != 3:
        raise ToolError("IMAGE_RENDER_DIMENSION_UNSUPPORTED", f"仅支持 3D/4D NIfTI: {path.name}")
    return {
        "data": np.nan_to_num(data, copy=False),
        "affine": np.asarray(image.affine, dtype=np.float64),
        "axis_codes": list(nib.aff2axcodes(image.affine)),
        "voxel_sizes_mm": [float(value) for value in image.header.get_zooms()[:3]],
        "canonicalized": original_codes != tuple(nib.aff2axcodes(image.affine)),
    }


def _normalize(array: np.ndarray) -> np.ndarray:
    finite = array[np.isfinite(array)]
    if not finite.size:
        return np.zeros(array.shape, dtype=np.uint8)
    low, high = np.percentile(finite, [1, 99])
    if high <= low:
        return np.zeros(array.shape, dtype=np.uint8)
    return (np.clip((array - low) / (high - low), 0, 1) * 255).astype(np.uint8)


def _volume_canvas(Image: Any, arrays: list[np.ndarray], mode: str, parameters: dict[str, Any], rows: list[dict[str, Any]]) -> Any:
    if mode == "roi_crop":
        return _roi_crop_canvas(Image, arrays, parameters, rows)
    if mode == "roi_value_map":
        return _roi_value_map_canvas(Image, arrays, parameters, rows)
    base = arrays[0]
    if len(arrays) > 1 and arrays[1].shape != base.shape:
        raise ToolError("IMAGE_RENDER_SPACE_MISMATCH", "叠加影像的体素矩阵不一致，不能声称像素级对齐")
    indices = parameters.get("slice_indices")
    if not isinstance(indices, list) or not indices:
        indices = [base.shape[axis] // 2 for axis in range(3)]
    panels = []
    suvr_scale = _suvr_display_scale(base, parameters) if mode == "suvr_map" else None
    for axis in range(3):
        index = max(0, min(int(indices[min(axis, len(indices) - 1)]), base.shape[axis] - 1))
        source_values = np.take(base, index, axis=axis)
        if mode == "suvr_map":
            assert suvr_scale is not None
            reference = float(parameters.get("reference_mean") or 0)
            if reference <= 0:
                raise ToolError("SUVR_REFERENCE_REQUIRED", "suvr_map 需要量化结果中实际使用的正数 reference_mean")
            rgb = _absolute_color_image(
                np.rot90(source_values / reference),
                float(suvr_scale["minimum"]),
                float(suvr_scale["maximum"]),
            )
        else:
            source = np.rot90(_normalize(source_values))
            rgb = np.repeat(source[:, :, None], 3, axis=2)
        if len(arrays) > 1:
            overlay = np.take(arrays[1], min(index, arrays[1].shape[axis] - 1), axis=axis)
            overlay = np.rot90(overlay)
            if mode == "label_overlay":
                mask = overlay > 0
                rgb[mask, 0] = 255
                rgb[mask, 1] = (rgb[mask, 1] * 0.35).astype(np.uint8)
                rgb[mask, 2] = (rgb[mask, 2] * 0.35).astype(np.uint8)
            else:
                heat = _normalize(overlay)
                rgb[:, :, 0] = np.maximum(rgb[:, :, 0], heat)
                rgb[:, :, 1] = (rgb[:, :, 1] * 0.65).astype(np.uint8)
        panels.append(Image.fromarray(rgb).resize((320, 320)))
    canvas = Image.new("RGB", (960, 380 if mode == "suvr_map" else 350), "white")
    for index, panel in enumerate(panels):
        canvas.paste(panel, (index * 320, 0))
    from PIL import ImageDraw
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 326), "axial L-R | coronal L-R | sagittal P-A (canonical RAS)", fill="black")
    draw.text((700, 326), f"mode={mode}", fill="black")
    if suvr_scale is not None:
        low, high = float(suvr_scale["minimum"]), float(suvr_scale["maximum"])
        for x in range(240):
            value = low + (high - low) * x / 239
            draw.line((350 + x, 352, 350 + x, 365), fill=_value_color(value, low, high))
        draw.text((270, 350), f"SUVR {low:.2f}", fill="black")
        draw.text((600, 350), f"{high:.2f}; ref={float(parameters['reference_mean']):.4g}", fill="black")
    return canvas


def _suvr_display_scale(array: np.ndarray, parameters: dict[str, Any]) -> dict[str, float]:
    reference = float(parameters.get("reference_mean") or 0)
    if reference <= 0:
        raise ToolError("SUVR_REFERENCE_REQUIRED", "suvr_map 需要量化结果中实际使用的正数 reference_mean")
    values = array[np.isfinite(array)] / reference
    positive = values[values >= 0]
    observed = float(np.percentile(positive, 99)) if positive.size else 0.0
    low = float(parameters.get("color_min") if parameters.get("color_min") is not None else 0.0)
    high = float(parameters.get("color_max") if parameters.get("color_max") is not None else max(2.0, np.ceil(observed * 2) / 2))
    if high <= low:
        raise ToolError("SUVR_COLOR_SCALE_INVALID", "SUVR 数值色标上限必须大于下限")
    return {"minimum": low, "maximum": high, "observed_p99": observed}


def _absolute_color_image(array: np.ndarray, low: float, high: float) -> np.ndarray:
    fraction = np.clip((np.nan_to_num(array, nan=low) - low) / (high - low), 0.0, 1.0)
    red = 40 + 215 * fraction
    green = 90 + 100 * (1 - np.abs(2 * fraction - 1))
    blue = 230 - 190 * fraction
    return np.stack((red, green, blue), axis=2).astype(np.uint8)


def _roi_crop_canvas(Image: Any, arrays: list[np.ndarray], parameters: dict[str, Any], rows: list[dict[str, Any]]) -> Any:
    base, labels = arrays[:2]
    if labels.shape != base.shape:
        raise ToolError("IMAGE_RENDER_SPACE_MISMATCH", "ROI 标签与底图体素矩阵不一致")
    regions = {str(value).upper() for value in parameters.get("regions") or []}
    if not regions:
        raise ToolError("ROI_RENDER_REGIONS_REQUIRED", "roi_crop 需要明确 regions")
    label_ids: set[int] = set()
    for row in rows:
        if str(row.get("region") or row.get("canonical_name") or row.get("region_name") or "").upper() in regions:
            label_ids.update(_row_label_ids(row))
    if not label_ids:
        raise ToolError("ROI_LABEL_MAPPING_MISSING", "量化结果中没有所选脑区的真实标签编号")
    mask = np.isin(np.rint(labels).astype(np.int64), list(label_ids))
    coordinates = np.argwhere(mask)
    if not coordinates.size:
        raise ToolError("ROI_LABEL_NOT_PRESENT", "所选脑区标签在标签图中不存在")
    center = np.rint(coordinates.mean(axis=0)).astype(int)
    panels = []
    for axis in range(3):
        source = np.rot90(_normalize(np.take(base, int(center[axis]), axis=axis)))
        roi_mask = np.rot90(np.take(mask, int(center[axis]), axis=axis))
        visible = np.argwhere(roi_mask)
        if visible.size:
            y0, x0 = visible.min(axis=0)
            y1, x1 = visible.max(axis=0)
        else:
            y0, x0 = 0, 0
            y1, x1 = source.shape[0] - 1, source.shape[1] - 1
        padding = max(8, int(max(y1 - y0 + 1, x1 - x0 + 1) * 0.5))
        y0, y1 = max(0, y0 - padding), min(source.shape[0] - 1, y1 + padding)
        x0, x1 = max(0, x0 - padding), min(source.shape[1] - 1, x1 + padding)
        rgb = np.repeat(source[:, :, None], 3, axis=2)
        boundary = roi_mask & ~(
            np.roll(roi_mask, 1, 0) & np.roll(roi_mask, -1, 0)
            & np.roll(roi_mask, 1, 1) & np.roll(roi_mask, -1, 1)
        )
        rgb[boundary] = (240, 65, 45)
        panels.append(Image.fromarray(rgb[y0:y1 + 1, x0:x1 + 1]).resize((320, 320)))
    return _annotated_canvas(Image, panels, f"mode=roi_crop regions={','.join(sorted(regions))}")


def _roi_value_map_canvas(Image: Any, arrays: list[np.ndarray], parameters: dict[str, Any], rows: list[dict[str, Any]]) -> Any:
    base = arrays[0] if len(arrays) > 1 else None
    labels = arrays[1] if len(arrays) > 1 else arrays[0]
    if base is not None and base.shape != labels.shape:
        raise ToolError("IMAGE_RENDER_SPACE_MISMATCH", "ROI 标签与底图体素矩阵不一致")
    metric = str(parameters.get("metric") or "")
    if not metric:
        raise ToolError("ROI_RENDER_METRIC_REQUIRED", "roi_value_map 需要 metric")
    regions = {str(value).upper() for value in parameters.get("regions") or []}
    values: dict[int, float] = {}
    units: set[str] = set()
    for row in rows:
        region = str(row.get("region") or row.get("canonical_name") or row.get("region_name") or "").upper()
        if regions and region not in regions:
            continue
        value = _row_metric_value(row, metric)
        label_ids = _row_label_ids(row)
        if value is None or not label_ids:
            continue
        for label_id in label_ids:
            values[label_id] = value
        if row.get("unit"):
            units.add(str(row["unit"]))
    if not values:
        raise ToolError("ROI_VALUE_MAPPING_MISSING", "量化结果缺少脑区标签编号或所选指标值")
    if len(units) > 1:
        raise ToolError("ROI_VALUE_UNIT_MISMATCH", "ROI 数值图包含不一致单位")
    low, high = min(values.values()), max(values.values())
    panels = []
    indices = parameters.get("slice_indices")
    if not isinstance(indices, list) or not indices:
        selected_mask = np.isin(np.rint(labels).astype(np.int64), list(values))
        coordinates = np.argwhere(selected_mask)
        indices = np.rint(coordinates.mean(axis=0)).astype(int).tolist() if coordinates.size else [value // 2 for value in labels.shape]
    rounded_labels = np.rint(labels).astype(np.int64)
    for axis in range(3):
        index = max(0, min(int(indices[min(axis, len(indices) - 1)]), labels.shape[axis] - 1))
        label_slice = np.rot90(np.take(rounded_labels, index, axis=axis))
        if base is None:
            rgb = np.zeros((*label_slice.shape, 3), dtype=np.uint8)
        else:
            gray = np.rot90(_normalize(np.take(base, index, axis=axis)))
            rgb = np.repeat((gray * 0.35).astype(np.uint8)[:, :, None], 3, axis=2)
        for label_id, value in values.items():
            mask = label_slice == label_id
            if np.any(mask):
                rgb[mask] = _value_color(value, low, high)
        panels.append(Image.fromarray(rgb).resize((320, 320)))
    unit = next(iter(units), str(parameters.get("unit") or "as recorded"))
    return _annotated_canvas(Image, panels, f"roi_value_map {metric} [{unit}] min={low:.4g} max={high:.4g}")


def _annotated_canvas(Image: Any, panels: list[Any], annotation: str) -> Any:
    canvas = Image.new("RGB", (960, 350), "white")
    for index, panel in enumerate(panels):
        canvas.paste(panel, (index * 320, 0))
    from PIL import ImageDraw
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 326), "axial L-R | coronal L-R | sagittal P-A (canonical RAS)", fill="black")
    draw.text((420, 326), annotation[:88], fill="black")
    return canvas


def _row_label_ids(row: dict[str, Any]) -> set[int]:
    values = row.get("component_label_ids")
    if isinstance(values, list):
        try:
            return {int(value) for value in values}
        except (TypeError, ValueError):
            return set()
    for key in ("label_id", "region_id", "segmentation_label", "roi_id"):
        value = row.get(key)
        if value is not None:
            try:
                return {int(value)}
            except (TypeError, ValueError):
                return set()
    return set()


def _row_metric_value(row: dict[str, Any], metric: str) -> float | None:
    value = row.get("value") if str(row.get("metric") or "") == metric else row.get(metric)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _value_color(value: float, low: float, high: float) -> tuple[int, int, int]:
    fraction = 0.5 if high <= low else (value - low) / (high - low)
    fraction = max(0.0, min(1.0, fraction))
    return int(40 + 215 * fraction), int(90 + 100 * (1 - abs(2 * fraction - 1))), int(230 - 190 * fraction)


def _roi_chart(Image: Any, ImageDraw: Any, rows: list[dict[str, Any]], parameters: dict[str, Any]) -> Any:
    metric = str(parameters.get("metric") or "value")
    regions = {str(value).upper() for value in parameters.get("regions") or []}
    selected = []
    units: set[str] = set()
    for row in rows:
        region = str(row.get("region") or row.get("canonical_name") or row.get("region_name") or "")
        if regions and region.upper() not in regions:
            continue
        value = _row_metric_value(row, metric)
        if value is not None:
            selected.append((region, value))
            if row.get("unit"):
                units.add(str(row["unit"]))
    if not selected:
        raise ToolError("ROI_CHART_VALUES_MISSING", f"roi_chart 缺少指标 {metric}")
    if len(units) > 1:
        raise ToolError("ROI_CHART_UNIT_MISMATCH", "ROI 图表包含不一致单位")
    selected = selected[:20]
    canvas = Image.new("RGB", (960, 520), "white")
    draw = ImageDraw.Draw(canvas)
    maximum = max(abs(value) for _, value in selected) or 1.0
    for index, (region, value) in enumerate(selected):
        y = 28 + index * 23
        width = int(560 * abs(value) / maximum)
        draw.text((10, y), region[:34], fill="black")
        draw.rectangle((300, y, 300 + width, y + 14), fill=(36, 133, 116))
        draw.text((870, y), f"{value:.4g}", fill="black")
    unit = next(iter(units), str(parameters.get("unit") or "as recorded"))
    draw.text((10, 495), f"metric={metric} unit={unit}", fill="black")
    return canvas
