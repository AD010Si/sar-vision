# Roadmap: P2, SAR ship detection and SAR + optical building segmentation

Targets the kind of work done at GalaxEye (SAR + optical satellites), Pixxel, Sagar Defence (maritime) and Digantara.

| # | Milestone | What gets built | New skills | Where |
|---|---|---|---|---|
| M1 | **Data + SAR basics** | SSDD to YOLO axis-aligned and rotated labels; geometry, crowding and contrast analysis; speckle estimation and Lee filter | SAR imaging (speckle, backscatter), oriented bounding boxes | Laptop |
| M2 | **Ship detector** | YOLO11s with axis-aligned vs rotated boxes, with and without speckle filtering; evaluation inshore vs offshore on equal terms | Oriented object detection, rotated IoU, controlled ablations | Kaggle GPU |
| M3 | **SAR + optical buildings** | SpaceNet 6 (Rotterdam): stream the SAR and optical tiles from AWS on Kaggle; U-Net on SAR only, optical only, and SAR + optical fused; building F1 | Geospatial rasters (GeoTIFF, rasterio), multimodal fusion, large-data pipelines | Kaggle GPU |
| M4 | **Full-scene inference** | Mosaic tiles into a georeferenced scene; sliding-window inference with overlap and merging; output GeoJSON with map coordinates | Tiled inference, coordinate reference systems, GIS outputs | Laptop |
| M5 | **Showcase** | README with results, figures, limitations | Technical writing | Laptop |

## Data

- **SSDD** (Apache-2.0): 1,160 SAR chips, 2,587 ships with polygons. https://github.com/TianwenZhang0825/Official-SSDD
- **SpaceNet 6** (CC BY-SA 4.0): Rotterdam, 3,401 training tiles of quad-polarisation SAR (41 GB) and matching optical imagery, building footprints. `s3://spacenet-dataset/spacenet/SN6_buildings/` (public, no account needed).
