import argparse
import json
from pathlib import Path
import numpy as np
from tempolam.metrics import recall_at_one


def load_split(path, key, metadata_path):
    with np.load(path, allow_pickle=False) as arrays:
        embeddings = arrays[key]
    sidecar = metadata_path or str(path)+".metadata.json"
    return embeddings, json.loads(Path(sidecar).read_text())


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--embeddings", help="Combined NPZ with legacy query and gallery keys")
    source.add_argument("--query-export", help="TEST NPZ from export_event_embeddings.py")
    parser.add_argument("--gallery-export", help="DEV NPZ from export_event_embeddings.py")
    parser.add_argument("--encoder", choices=["ece","pool","gru","dino"], default="ece")
    parser.add_argument("--query-meta")
    parser.add_argument("--gallery-meta")
    parser.add_argument("--paper-cohort", action="store_true",
                        help="Validate counts for the 317-query / 127-gallery paper diagnostic")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.query_export:
        if not args.gallery_export:
            parser.error("--query-export requires --gallery-export")
        query, qmeta = load_split(args.query_export, args.encoder, args.query_meta)
        gallery, gmeta = load_split(args.gallery_export, args.encoder, args.gallery_meta)
    else:
        if args.gallery_export or not (args.query_meta and args.gallery_meta):
            parser.error("--embeddings needs both metadata files and no --gallery-export")
        with np.load(args.embeddings, allow_pickle=False) as arrays:
            query, gallery = arrays["query"], arrays["gallery"]
        qmeta = json.loads(Path(args.query_meta).read_text())
        gmeta = json.loads(Path(args.gallery_meta).read_text())
    if args.paper_cohort:
        counts = (len(qmeta),len({x["trajectory"] for x in qmeta}),
                  len(gmeta),len({x["trajectory"] for x in gmeta}))
        # Class identities may have several valid target-parameter values.
        # Target equality is checked separately by the retrieval metric.
        classes = {x.get("event_class",x["semantic"]) for x in qmeta+gmeta}
        if counts != (317,100,127,40) or len(classes)!=13:
            raise ValueError("Expected 317 events / 100 TEST trajectories, 127 / 40 DEV, 13 event classes")
    result = {"global":recall_at_one(query,gallery,qmeta,gmeta),
              "within_task":recall_at_one(query,gallery,qmeta,gmeta,True)}
    Path(args.output).write_text(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
