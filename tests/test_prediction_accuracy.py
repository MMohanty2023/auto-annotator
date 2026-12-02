"""Prediction-CSV accuracy: generic 'images' truth column -> brand folder; trained vs untrained."""

from beviq.prediction_accuracy import evaluate_csv

HEADER = "Model_Name,Model_Path,Image,Folder,True_Bottle,Correct,Model_Class_ID,Predicted_Bottle,Confidence,X1,Y1,X2,Y2\n"


def test_folder_truth_and_trained_split(tmp_path):
    rows = [
        "best,m,Rico Bay__Rico Bay_0.jpg,images\\Rico Bay,images,False,333,Rico Bay,0.96,1,2,3,4",
        "best,m,Rico Bay__Rico Bay_1.jpg,images\\Rico Bay,images,False,,NO DETECTION,,,,,",
        "best,m,Bet__Bet_0.jpg,images\\Bet,images,False,,NO DETECTION,,,,,",
        "best,m,Pisa__Pisa_0.jpg,images\\Pisa,images,False,85,Fresh Whiskey,0.8,1,2,3,4",
        # two rows for one image: highest confidence wins
        "best,m,Righteous__Righteous_14.jpg,images\\Righteous,images,False,601,The Fifth Cup,0.51,1,2,3,4",
        "best,m,Righteous__Righteous_14.jpg,images\\Righteous,images,False,337,Righteous,0.85,1,2,3,4",
    ]
    path = tmp_path / "pred.csv"
    path.write_text(HEADER + "\n".join(rows) + "\n", encoding="utf-8")
    r = evaluate_csv(path, model_classes=["Rico Bay", "Righteous", "Fresh Whiskey"])
    assert r["ground_truth_source"].startswith("folder name")
    assert r["overall"]["images"] == 5 and r["overall"]["correct"] == 2
    assert r["trained_brands"]["images"] == 3 and r["trained_brands"]["correct"] == 2
    assert r["untrained_brands"]["wrong_brand"] == 1          # Pisa predicted as Fresh Whiskey
    pisa = next(b for b in r["per_brand"] if b["brand"] == "Pisa")
    assert pisa["in_model"] is False and pisa["most_confused_with"] == "Fresh Whiskey"


def test_real_truth_column_is_used_when_present(tmp_path):
    path = tmp_path / "p.csv"
    path.write_text("Image,Folder,Ground_Truth,Predicted_Brand,Confidence\n"
                    "a.jpg,x,Coke,Coke,0.9\nb.jpg,x,Pepsi,Coke,0.8\n", encoding="utf-8")
    r = evaluate_csv(path)
    assert r["ground_truth_source"] == "column 'Ground_Truth'"
    assert r["overall"]["accuracy"] == 0.5
