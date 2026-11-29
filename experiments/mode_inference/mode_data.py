"""Selective reader for the original DYNAMO MATLAB v5 session files."""
import csv
import hashlib
import json
import struct
import zlib

import numpy as np

WIDTHS=(29,23,65,56)
REPEATS=range(3,8)
PROTOCOLS=("historical_epoch","grouped_trial_id")
DEV_HASH="9eff04211fd02b290328b94cbadd24156c8c3394ac94a372dce616117ff12105"


def require(ok,message):
    if not ok:
        raise ValueError(message)


def read_csv(path):
    with path.open(newline="",encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def digest(keys):
    return hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()


def catalog_and_folds(root):
    """Verify exact Stage A outer memberships against archived hashes."""
    path=root/"inputs"
    rows=[r for r in read_csv(path/"split_catalog.csv")
          if r["final_split"]=="development_train"]
    entries={r["group_key"]:dict(session=int(r["session_id"])+1,
             row=int(r["original_trial_index"]),trial=int(r["trial_id"]),
             mode=int(r["mode"]),direction=int(r["direction"])) for r in rows}
    require(len(rows)==len(entries)==2422 and digest(entries)==DEV_HASH,"Incorrect Development catalog")
    archive=json.loads((path/"fold_manifest.json").read_bytes())
    historical={(v["repeat"],v["fold"]):v for v in archive}
    require(len(archive)==len(historical)==25,"Incorrect number of archived outer folds")
    for info in historical.values():
        tr,va=map(set,(info["train"],info["validation"]))
        require(tr|va==set(entries) and not tr&va,"Invalid archived outer membership")
        require(digest(tr)==info["train_sha256"] and digest(va)==info["validation_sha256"],
                "Archived membership digest mismatch")
    predictions=read_csv(path/"epoch_mode_probabilities.csv")
    records=read_csv(path/"classifier_fit_records.csv")
    fits={(v["protocol"],int(v["repeat"]),int(v["fold"]),int(v["session"])):v for v in records}
    require(len(records)==len(fits)==200,"Incorrect Stage A fit count")
    baseline={}
    for v in predictions:
        key=(v["protocol"],int(v["repeat"]),int(v["fold"]),int(v["session"]))
        k=v["group_key"]
        e=entries[k]
        require((key[3],int(v["original_trial_index"]),int(v["trial_id"]),int(v["true_mode"]))
                ==(e["session"],e["row"],e["trial"],e["mode"]),"Stage A epoch identity mismatch")
        q=np.array([float(v["probability_active"]),float(v["probability_passive"])])
        require(np.isfinite(q).all() and np.all((0<=q)&(q<=1)) and abs(q.sum()-1)<1e-12
                and int(v["predicted_mode"])==int(q.argmax()),"Invalid Stage A probability encoding")
        baseline.setdefault(key,{})
        require(k not in baseline[key],"Duplicate Stage A epoch")
        baseline[key][k]=int(v["predicted_mode"]),float(q[0]),float(q[1])
    require(len(predictions)==2*5*2422 and baseline.keys()==fits.keys(),"Missing Stage A predictions")
    folds={}
    for protocol in PROTOCOLS:
        for repeat in REPEATS:
            seen=set()
            for fold in range(1,6):
                for s in range(1,5):
                    key=protocol,repeat,fold,s
                    session={k for k,e in entries.items() if e["session"]==s}
                    val=set(baseline[key])
                    require(val<=session and not val&seen,"Invalid Stage A outer coverage")
                    seen|=val
                    train=session-val
                    info=fits[key]
                    require(digest(train)==info["train_sha256"] and digest(val)==info["validation_sha256"]
                            and int(info["seed"])==1000*repeat+42+fold and info["status"]=="converged",
                            "Stage A fold hash or seed mismatch")
                    if protocol=="historical_epoch":
                        require(val==session.intersection(historical[repeat,fold]["validation"]),
                                "Stage A and archived historical folds differ")
                    else:
                        require(not {entries[k]["trial"] for k in train}&{entries[k]["trial"] for k in val},
                                "Grouped outer split crosses a physical trial")
                    folds[key]=(sorted(train,key=lambda k:entries[k]["row"]),
                                sorted(val,key=lambda k:entries[k]["row"]))
            require(seen==set(entries),"Incomplete outer repeat")
    return entries,folds,baseline


def features(path,entries,keys,width):
    """Decode count and identity fields only for requested Development rows."""
    selected={entries[k]["row"]:(k,entries[k]) for k in keys}
    required={"S1_spikes","S1_unit_guide","bin_size","idx_movement_on","trialID","ctrHoldBump"}
    result={}
    guide=None
    with path.open("rb") as f:
        mat=MatStream(f)
        flags,dims,name,fields,_=mat.matrix()
        require(name=="trial_data" and flags&255==2 and required.issubset(fields)
                and max(selected)<np.prod(dims),"Unexpected session MAT layout")
        for i in range(max(selected)+1):
            row={}
            for field in fields:
                if i in selected and field in required:
                    row[field]=mat.numeric_matrix()
                else:
                    _,_,_,end=mat.tag()
                    mat.skip_to(end)
            if i not in selected:
                continue
            k,e=selected[i]
            require(row["trialID"].item()==e["trial"] and row["ctrHoldBump"].item()==e["mode"]
                    and row["bin_size"].item()==.01,f"MAT identity or bin mismatch: {k}")
            start=int(round(float(row["idx_movement_on"].item())))-1
            x=row["S1_spikes"]
            require(x.ndim==2 and x.shape[1]==width and 0<=start<=x.shape[0]-60,
                    f"Invalid historical crop: {k}")
            x=x[start:start+21].astype(np.float32)
            require(np.isfinite(x).all() and (x>=0).all() and np.equal(x,np.floor(x)).all(),
                    f"Invalid counts: {k}")
            g=row["S1_unit_guide"]
            require(g.shape==(width,2) and len(set(map(tuple,g)))==width,"Invalid unit guide")
            if guide is None:
                guide=g.copy()
            else:
                require(np.array_equal(guide,g),f"Unit order changed: {k}")
            result[k]=np.sqrt(x)
    require(result.keys()==set(keys),"Missing requested Development epochs")
    return result


class MatStream:
    """Selective reader for the original little-endian compressed MATLAB v5
    files. The stream skips unrelated matrix payloads without decoding or
    retaining their observations. No general MATLAB-format support is implied.
    """
    NUMERIC = {1: "i1", 2: "u1", 3: "<i2", 4: "<u2", 5: "<i4", 6: "<u4",
               7: "<f4", 9: "<f8", 12: "<i8", 13: "<u8"}

    def __init__(self, stream):
        self.stream = stream
        header = stream.read(128)
        tag = stream.read(8)
        if not header.startswith(b"MATLAB 5.0") or header[126:] != b"IM" or len(tag) != 8:
            raise ValueError("Expected the original little-endian MATLAB v5 data")
        kind, self.left = struct.unpack("<II", tag)
        if kind != 15:
            raise ValueError("Expected a compressed MATLAB matrix")
        self.decoder = zlib.decompressobj()
        self.buffer = b""
        self.offset = self.position = 0

    def read(self, count, keep=True):
        if count < 0:
            raise ValueError("Inconsistent MATLAB element length")
        parts = []
        while count:
            if self.offset == len(self.buffer):
                chunk = self.stream.read(min(131072, self.left))
                if not chunk:
                    raise EOFError("Truncated MATLAB stream")
                self.left -= len(chunk)
                self.buffer = self.decoder.decompress(chunk)
                self.offset = 0
            size = min(count, len(self.buffer) - self.offset)
            if keep:
                parts.append(self.buffer[self.offset:self.offset + size])
            self.offset += size
            self.position += size
            count -= size
        return b"".join(parts) if keep else None

    def skip_to(self, end):
        self.read(end - self.position, keep=False)

    def tag(self):
        raw = self.read(8)
        kind, size = struct.unpack("<II", raw)
        inline_size = kind >> 16
        if inline_size:
            if inline_size > 4:
                raise ValueError("Invalid MATLAB small element")
            return kind & 65535, inline_size, raw[4:4 + inline_size], self.position
        return kind, size, None, self.position + ((size + 7) // 8) * 8

    def element(self):
        kind, size, inline, end = self.tag()
        if inline is not None:
            return kind, inline
        data = self.read(size)
        self.skip_to(end)
        return kind, data

    def matrix(self):
        kind, _, inline, end = self.tag()
        if kind != 14 or inline is not None:
            raise ValueError("Expected a MATLAB matrix")
        flags = struct.unpack("<II", self.element()[1])[0]
        dims = tuple(np.frombuffer(self.element()[1], dtype="<i4").tolist())
        name = self.element()[1].decode("ascii")
        fields = ()
        if flags & 255 == 2:
            width = struct.unpack("<I", self.element()[1])[0]
            names = self.element()[1]
            if not width or len(names) % width:
                raise ValueError("Invalid MATLAB struct field table")
            fields = tuple(names[i:i + width].split(b"\0", 1)[0].decode("ascii")
                           for i in range(0, len(names), width))
        return flags, dims, name, fields, end

    def numeric_matrix(self):
        flags, dims, _, _, end = self.matrix()
        if flags & 0x800 or flags & 255 not in range(6, 16):
            raise ValueError("Expected a real dense numeric MATLAB field")
        kind, raw = self.element()
        self.skip_to(end)
        if kind not in self.NUMERIC:
            raise ValueError("Unsupported numeric MATLAB field type")
        return np.frombuffer(raw, dtype=self.NUMERIC[kind]).reshape(dims, order="F")

    def session(self, selected, read_to_end):
        flags, dims, _, fields, end = self.matrix()
        if flags & 255 != 2 or not selected or max(selected) >= int(np.prod(dims)):
            raise ValueError("Expected a MATLAB trial struct with the catalog rows")
        signals = {}
        for row in range(max(selected) + 1):
            if row not in selected:
                for _ in fields:
                    _, _, _, field_end = self.tag()
                    self.skip_to(field_end)
                continue
            entry = selected[row]
            required = {"S1_spikes", "idx_movement_on", "bin_size", "trialID",
                        "ctrHoldBump", "tgtDir" if entry.mode == 0 else "bumpDir",
                        *GROUPS}
            raw = {}
            for field in fields:
                if field in required:
                    raw[field] = self.numeric_matrix()
                else:
                    _, _, _, field_end = self.tag()
                    self.skip_to(field_end)
            if required.difference(raw):
                raise ValueError(f"Missing data fields: {sorted(required.difference(raw))}")
            signals[entry] = crop_trial(entry, raw)
        if read_to_end:
            self.skip_to(end)
        return signals
