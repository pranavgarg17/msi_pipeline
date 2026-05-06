total_slides : 150
readable_slides : 133

Tile Extraction : 

tile_px : 299
tile_um : 10x
qc : Grayscale

Feature Extraction :

model_used = ctranspath
tile_px = 299
tile_um = "10x"

Model Training

attention MIL :
 "auc": {
        "msi_status_final": [
            0.9481481481481482,
            0.9481481481481482
        ]
    },
    "ap": {
        "msi_status_final": [
            0.7715087381754049,
            0.9872681704260652
        ]
    }

transMIL :
    "auc": {
            "msi_status_final": [
                0.9435483870967742,
                0.9435483870967742
            ]
        },
        "ap": {
            "msi_status_final": [
                0.8705118411000764,
                0.9846839478162547
            ]
        }
    
Threshold :
cat 0 : opt. threshold: 0.631
cat 1 : opt. threshold: 0.550