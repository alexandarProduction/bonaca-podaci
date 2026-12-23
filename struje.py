#!/usr/bin/env python3
"""
Struje na površini i temperatura mora za kartu u aplikaciji Bonaca.

Izvor je model Adriac (Arpae Emilia-Romagna, mreža od 1 km, licenca CC BY 4.0). Dva dnevna fajla imaju
zajedno oko 2,8 GB, jer sadrže sve dubine. Ova skripta uzima samo površinu, na svaka 3 sata, preračuna je
na pravilnu mrežu od 0,03 stepena i pravi jedan fajl (struje.json) koji telefon može da preuzme.

    python struje.py --izlaz izlaz                       preuzme posljednju prognozu i obradi je
    python struje.py --izlaz izlaz --fajlovi A.nc B.nc   isto, od fajlova na disku (struja, temperatura)

Ako nešto u podacima izgleda pogrešno, skripta staje s greškom i ne pravi fajl: bolje jučerašnje struje nego netačne.
Zapis fajla čita src/karta/polje.ts u projektu aplikacije.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import netCDF4
import numpy as np

ADRESA = "https://dati-simc.arpae.it/opendata/adriac"
LON0, LAT0, LON1, LAT1, D = 12.0, 40.0, 20.0, 46.0, 0.03
KORAK, NAJVISE_KORAKA = 10800, 25
# x = bajt * k + o, isto kao ZAPIS u src/karta/polje.ts
ZAPIS = {"cu": (0.036, -4.572), "cv": (0.036, -4.572), "m": (0.125, 0.0)}

U_IMENA = ["u_eastward", "u_sur_eastward", "uo", "water_u", "u_east", "ucur", "u_sur", "u"]
V_IMENA = ["v_northward", "v_sur_northward", "vo", "water_v", "v_north", "vcur", "v_sur", "v"]
T_IMENA = ["temp", "thetao", "temp_sur", "temperature", "water_temp", "votemper", "sst", "tos"]
DUBINE = ("s_rho", "s_w", "sigma", "depth", "lev", "layer", "z_", "deptht", "z")


class Greska(Exception):
    """Podaci nisu onakvi kakve očekujemo."""


class NijeSpremno(Exception):
    """Fajla još nema, ili nije do kraja postavljen na server. Sljedeći pokušaj je za nekoliko sati."""


def javi(*x) -> None:
    print(*x, flush=True)


# ---------- preuzimanje ----------

def imena(dan: dt.date) -> tuple[str, str]:
    """Fajl sa strujom i fajl s temperaturom."""
    return tuple(f"{dan:%Y%m%d}_adriac_1km_his_{v}_fc.nc.gz" for v in ("cur", "temp"))


def posljednja(danas: dt.date) -> dt.date:
    """Dan posljednje prognoze za koju su na serveru oba fajla."""
    r = subprocess.run(["curl", "-fsSL", "--retry", "4", "--retry-delay", "15", "--max-time", "90", f"{ADRESA}/"], capture_output=True, text=True)
    if r.returncode:
        raise NijeSpremno(f"Spisak fajlova nije dostupan: {r.stderr.strip()}")
    for d in (danas, danas - dt.timedelta(days=1), danas - dt.timedelta(days=2)):
        if all(f in r.stdout for f in imena(d)):
            return d
        javi(f"Prognoza od {d} još nije na serveru.")
    raise NijeSpremno("Na serveru nema nijedne prognoze iz posljednja tri dana.")


def preuzmi(ime: str, kuda: Path) -> Path:
    gz, url = kuda / ime, f"{ADRESA}/{ime}"
    javi("Preuzimam", url)
    r = subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-delay", "20", "--retry-all-errors", "-C", "-", "--connect-timeout", "30",
                        "--speed-limit", "20000", "--speed-time", "120", "-o", str(gz), url], capture_output=True, text=True)
    if r.returncode:
        raise NijeSpremno(f"Preuzimanje nije uspjelo: {r.stderr.strip()[-300:]}")
    javi(f"  {gz.stat().st_size / 1e6:.0f} MB, slobodno {shutil.disk_usage(kuda).free / 1e9:.1f} GB")
    r = subprocess.run(["gzip", "-d", "-f", str(gz)], capture_output=True, text=True)
    if r.returncode:
        raise NijeSpremno(f"Fajl nije cijeo: {r.stderr.strip()[-300:]}")
    nc = gz.with_suffix("")
    javi(f"  {nc.stat().st_size / 1e6:.0f} MB raspakovano")
    return nc


# ---------- čitanje modela ----------

def opis(ds: netCDF4.Dataset) -> str:
    red = [f"format {ds.data_model}, dimenzije: " + ", ".join(f"{k}={len(v)}" for k, v in ds.dimensions.items())]
    for k, v in ds.variables.items():
        jed = getattr(v, "units", "")
        red.append(f"  {k}({', '.join(v.dimensions)}) {v.dtype} {jed} {getattr(v, 'standard_name', '') or getattr(v, 'long_name', '')}".rstrip())
    return "\n".join(red)


def nadji(ds: netCDF4.Dataset, kandidati: list[str], standardna: tuple[str, ...]) -> netCDF4.Variable:
    mala = {k.lower(): v for k, v in ds.variables.items()}
    for k in kandidati:
        if k in mala and mala[k].ndim >= 3:
            return mala[k]
    for v in ds.variables.values():
        s = str(getattr(v, "standard_name", "")).lower()
        if v.ndim >= 3 and any(x in s for x in standardna):
            return v
    raise Greska(f"Nema nijedne od promjenljivih {kandidati}.\n{opis(ds)}")


def vremena(ds: netCDF4.Dataset, v: netCDF4.Variable) -> np.ndarray:
    """Vrijeme svakog koraka, u sekundama od 1970."""
    dim = v.dimensions[0]
    kandidati = [dim, "ocean_time", "time"] + [k for k, x in ds.variables.items() if x.dimensions == (dim,)]
    for k in kandidati:
        x = ds.variables.get(k)
        if x is not None and x.dimensions == (dim,) and " since " in str(getattr(x, "units", "")):
            kal = str(getattr(x, "calendar", "standard")).lower()
            t = netCDF4.num2date(x[:], x.units, kal if kal in ("standard", "gregorian", "proleptic_gregorian") else "proleptic_gregorian", only_use_cftime_datetimes=False, only_use_python_datetimes=True)
            return np.array([int(round((q - dt.datetime(1970, 1, 1)).total_seconds())) for q in np.atleast_1d(t)])
    raise Greska(f"Ne znam vrijeme koraka za {v.name}.\n{opis(ds)}")


def povrsina(ds: netCDF4.Dataset, v: netCDF4.Variable) -> int | None:
    """Koji je sloj po dubini na površini; None ako promjenljiva nema dubinu."""
    if v.ndim == 3:
        return None
    if v.ndim != 4:
        raise Greska(f"{v.name} ima {v.ndim} dimenzija: {v.dimensions}")
    dim, n = v.dimensions[1], v.shape[1]
    for k in (dim, "Cs_r", "s_rho", "depth", "lev"):
        x = ds.variables.get(k)
        if x is not None and x.dimensions == (dim,):
            z = np.ma.filled(x[:].astype(float), np.nan)
            i = int(np.nanargmin(np.abs(z)))
            if i not in (0, n - 1):
                raise Greska(f"Površina bi bila sloj {i} od {n} ({dim}: {z}), a treba da bude prvi ili posljednji.")
            javi(f"  {v.name}: površina je sloj {i + 1} od {n} ({dim} = {z[i]:.4g})")
            return i
    if not any(dim.lower().startswith(q) for q in DUBINE):
        raise Greska(f"Ne prepoznajem dubinu u {v.name}{v.dimensions}")
    javi(f"  {v.name}: nema vrijednosti za {dim}; uzimam posljednji sloj, jer ROMS broji od dna")
    return n - 1


def polozaj(ds: netCDF4.Dataset, v: netCDF4.Variable) -> tuple[np.ndarray, np.ndarray] | None:
    """Geografska dužina i širina čvorova na kojima stoji promjenljiva."""
    dy, dx = v.dimensions[-2:]
    ny, nx = v.shape[-2:]
    imena_ = str(getattr(v, "coordinates", "")).split() + list(ds.variables)
    lon = lat = None
    for k in imena_:
        x = ds.variables.get(k)
        if x is None or x.ndim not in (1, 2):
            continue
        m = k.lower()
        je_lon, je_lat = m.startswith(("lon", "nav_lon")) and "bnds" not in m, m.startswith(("lat", "nav_lat")) and "bnds" not in m
        if x.ndim == 2 and x.dimensions == (dy, dx) and (je_lon or je_lat):
            a = np.ma.filled(x[:].astype(float), np.nan)
        elif x.ndim == 1 and je_lon and x.dimensions == (dx,):
            a = np.broadcast_to(np.ma.filled(x[:].astype(float), np.nan), (ny, nx))
        elif x.ndim == 1 and je_lat and x.dimensions == (dy,):
            a = np.broadcast_to(np.ma.filled(x[:].astype(float), np.nan)[:, None], (ny, nx))
        else:
            continue
        if je_lon and lon is None:
            lon = a
        elif je_lat and lat is None:
            lat = a
    return None if lon is None or lat is None else (np.asarray(lon), np.asarray(lat))


def sloj(v: netCDF4.Variable, t: int, z: int | None) -> np.ndarray:
    a = v[t] if z is None else v[t, z]
    a = np.ma.filled(np.ma.asarray(a).astype(np.float32), np.nan)
    a[~(np.abs(a) < 1e4)] = np.nan   # ROMS kopno piše kao 1e37
    return a


def prosjek(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Sredina dvije susjedne strane ćelije; gdje je jedna na kopnu, važi druga."""
    return np.where(np.isnan(a), b, np.where(np.isnan(b), a, (a + b) / 2))


class Struja:
    """Brzina ka istoku i ka sjeveru u istim čvorovima, bez obzira na to kako je model piše."""

    def __init__(self, ds: netCDF4.Dataset):
        self.u = nadji(ds, U_IMENA, ("eastward_sea_water_velocity", "sea_water_x_velocity"))
        self.v = nadji(ds, V_IMENA, ("northward_sea_water_velocity", "sea_water_y_velocity"))
        self.zu, self.zv = povrsina(ds, self.u), povrsina(ds, self.v)
        self.t = vremena(ds, self.u)
        pu, pv = polozaj(ds, self.u), polozaj(ds, self.v)
        (ny, nx), (my, mx) = self.u.shape[-2:], self.v.shape[-2:]
        self.razmaknuta = (ny, nx) != (my, mx)
        if self.razmaknuta and (ny != my + 1 or nx != mx - 1):
            raise Greska(f"Neočekivan raspored čvorova: u {self.u.shape}, v {self.v.shape}")
        if pu is None:
            raise Greska(f"Nema položaja čvorova.\n{opis(ds)}")
        if self.razmaknuta:   # ROMS: u stoji na zapadnoj, v na južnoj strani ćelije; računamo u sredini unutrašnjih ćelija
            if pv is None:
                raise Greska("Nema položaja čvorova za v.")
            self.lon, self.lat = (pu[0][1:-1, :-1] + pu[0][1:-1, 1:]) / 2, (pu[1][1:-1, :-1] + pu[1][1:-1, 1:]) / 2
            druga = (pv[0][:-1, 1:-1] + pv[0][1:, 1:-1]) / 2
            if np.nanmax(np.abs(druga - self.lon)) > 0.02:
                raise Greska("Čvorovi za u i v se ne poklapaju.")
        else:
            self.lon, self.lat = pu
        ime = (self.u.name + " " + str(getattr(self.u, "standard_name", ""))).lower()
        if "east" in ime or self.u.name.lower() == "uo":
            self.ugao = None
            javi("  struja je već data ka istoku i ka sjeveru")
        else:
            self.ugao = self._ugao(ds)

    def _ugao(self, ds: netCDF4.Dataset) -> np.ndarray | None:
        """Koliko je osa x mreže okrenuta od istoka. Računa se iz položaja čvorova i poredi s poljem „angle”, ako ga ima."""
        lon, lat = self.lon, self.lat
        g = np.arctan2(np.gradient(lat, axis=1), np.gradient(lon, axis=1) * np.cos(np.radians(lat)))
        javi(f"  mreža je okrenuta za {np.degrees(np.nanmedian(g)):.1f}° (od {np.degrees(np.nanmin(g)):.1f}° do {np.degrees(np.nanmax(g)):.1f}°)")
        a = ds.variables.get("angle")
        if a is not None and a.ndim == 2:
            b = np.ma.filled(a[:].astype(float), np.nan)
            if self.razmaknuta:
                b = b[1:-1, 1:-1]
            if str(getattr(a, "units", "")).lower().startswith("deg"):
                b = np.radians(b)
            if b.shape == g.shape:
                r = np.degrees(np.nanmedian(np.abs(np.angle(np.exp(1j * (b - g))))))
                javi(f"  polje angle se od toga razlikuje {r:.2f}°")
                if r < 3:
                    return b
        return None if np.nanmax(np.abs(g)) < 1e-3 else g

    def uzmi(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        u, v = sloj(self.u, i, self.zu), sloj(self.v, i, self.zv)
        if self.razmaknuta:
            u, v = prosjek(u[1:-1, :-1], u[1:-1, 1:]), prosjek(v[:-1, 1:-1], v[1:, 1:-1])
        if self.ugao is not None:
            c, s = np.cos(self.ugao), np.sin(self.ugao)
            u, v = u * c - v * s, u * s + v * c
        return u, v


# ---------- pravilna mreža ----------

NX, NY = int(round((LON1 - LON0) / D)) + 1, int(round((LAT1 - LAT0) / D)) + 1


class Prenos:
    """Vrijednost čvora pravilne mreže je prosjek svih čvorova modela koji su mu najbliži (oko 2,4 x 3,3 km)."""

    def __init__(self, lon: np.ndarray, lat: np.ndarray):
        i, j = np.rint((lon - LON0) / D), np.rint((lat - LAT0) / D)
        self.ok = (i >= 0) & (j >= 0) & (i < NX) & (j < NY)
        self.q = (np.where(self.ok, j, 0) * NX + np.where(self.ok, i, 0)).astype(np.int64)

    def __call__(self, a: np.ndarray) -> np.ndarray:
        ok = self.ok & ~np.isnan(a)
        q = self.q[ok]
        n = np.bincount(q, minlength=NX * NY)
        with np.errstate(invalid="ignore"):
            return (np.bincount(q, weights=a[ok], minlength=NX * NY) / np.where(n, n, np.nan)).reshape(NY, NX)


def citaj_struju(ds: netCDF4.Dataset) -> dict:
    """Struja na svaka 3 sata, na pravilnoj mreži: t (sekunde), cu i cv (km/h); kopno je NaN."""
    st = Struja(ds); prenos = Prenos(st.lon, st.lat)
    ima = {int(q): i for i, q in enumerate(st.t) if q % KORAK == 0}
    if len(ima) < 2:
        raise Greska(f"Nema sati djeljivih sa 3: {[int(q) for q in st.t[:6]]}…")
    prvi, zadnji = min(ima), max(ima)
    niz = [prvi + i * KORAK for i in range(min(NAJVISE_KORAKA, (zadnji - prvi) // KORAK + 1))]
    if any(q not in ima for q in niz):
        raise Greska(f"Nedostaju sati u nizu: {sorted(ima)}")
    P = {"t": niz, "cu": [], "cv": []}
    for q in niz:
        u, v = st.uzmi(ima[q])
        P["cu"].append(prenos(u) * 3.6); P["cv"].append(prenos(v) * 3.6)
    P = {"t": niz, "cu": np.array(P["cu"]), "cv": np.array(P["cv"])}
    h = ds.variables.get("h")   # dubina mora u modelu, ako je ima; služi samo za sjenčenje karte
    if h is not None and h.ndim == 2 and h.shape == st.lon.shape:
        P["h"] = prenos(np.ma.filled(h[:].astype(np.float32), np.nan))
    return P


def dodaj_temperaturu(P: dict, ds: netCDF4.Dataset) -> None:
    T = nadji(ds, T_IMENA, ("sea_water_temperature", "sea_water_potential_temperature", "sea_surface_temperature"))
    z, t, pol = povrsina(ds, T), vremena(ds, T), polozaj(ds, T)
    if pol is None:
        raise Greska(f"Nema položaja čvorova za temperaturu.\n{opis(ds)}")
    ima = {int(q): i for i, q in enumerate(t)}
    # struja i temperatura moraju biti za isti sat; ako temperatura počinje ili završava ranije, skrati se niz
    n = [i for i, q in enumerate(P["t"]) if q in ima]
    if len(n) < 2 or n != list(range(n[0], n[-1] + 1)):
        raise Greska(f"Sati se ne poklapaju: struja {P['t'][:3]}…, temperatura {[int(q) for q in t[:3]]}…")
    for k in ("t", "cu", "cv"):
        P[k] = P[k][n[0]:n[-1] + 1]
    prenos = Prenos(*pol)
    kel = 273.15 if str(getattr(T, "units", "")).strip().lower() in ("k", "kelvin") else 0.0
    P["m"] = np.array([prenos(sloj(T, ima[q], z)) - kel for q in P["t"]])


def provjeri(P: dict) -> tuple[np.ndarray, dict]:
    """Čvorovi mora i brojke za zapisnik; greška ako podaci ne liče na Jadran."""
    kopno = np.isnan(P["cu"]).any(0) | np.isnan(P["cv"]).any(0) | np.isnan(P["m"]).any(0)
    kopno |= (np.abs(P["cu"]) + np.abs(P["cv"])).max(0) == 0   # neki fajlovi kopno pišu kao nulu
    more = ~kopno
    b = np.hypot(P["cu"], P["cv"])[:, more]
    m = P["m"][:, more]
    if not b.size:
        raise Greska("Nema nijednog čvora mora.")
    na = lambda lon, lat: bool(more[int(round((lat - LAT0) / D)), int(round((lon - LON0) / D))])
    s = {"koraka": len(P["t"]), "od": dt.datetime.fromtimestamp(P["t"][0], dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "cvorova": int(more.sum()),
         "brzina_prosjek_kmh": round(float(b.mean()), 2), "brzina_99_kmh": round(float(np.percentile(b, 99)), 2), "brzina_max_kmh": round(float(b.max()), 2),
         "temperatura_1_99": [round(float(x), 1) for x in np.percentile(m, [1, 99])]}
    # uz italijansku obalu između Ankone i Gargana struja po pravilu ide ka jugoistoku; ovo samo pišemo, ne prekidamo
    o = [(13.75, 43.75), (14.1, 43.2), (14.5, 42.65), (15.2, 42.15)]
    x = [(P["cu"][:, j, i].mean(), P["cv"][:, j, i].mean()) for i, j in ((int(round((a - LON0) / D)), int(round((c - LAT0) / D))) for a, c in o) if more[j, i]]
    if x:
        s["uz_italiju_kmh"] = [round(float(np.mean([q[0] for q in x])), 2), round(float(np.mean([q[1] for q in x])), 2)]
    javi("Provjera:", json.dumps(s, ensure_ascii=False))
    uslovi = {
        "bar 16 koraka": len(P["t"]) >= 16,
        "broj čvorova mora": 12000 < s["cvorova"] < 24000,
        "more je more": na(16.0, 43.0) and na(18.0, 41.8) and na(13.0, 44.7) and na(18.7, 42.0),
        "kopno je kopno": not na(13.0, 43.0) and not na(17.5, 44.0) and not na(16.2, 45.2),
        "brzina": 0.05 < s["brzina_prosjek_kmh"] < 3 and s["brzina_99_kmh"] < 9,
        "temperatura": 2 < s["temperatura_1_99"][0] <= s["temperatura_1_99"][1] < 33,
    }
    lose = [k for k, v in uslovi.items() if not v]
    if lose:
        raise Greska("Podaci ne izgledaju ispravno: " + ", ".join(lose))
    return more, s


# ---------- zapis ----------

def pojasevi(more: np.ndarray) -> list[int]:
    """Čvorovi mora kao niz „preskoči, uzmi, preskoči, uzmi…”."""
    promjena = np.flatnonzero(np.diff(np.concatenate([[False], more.ravel(), [False]]).astype(np.int8)))
    niz, q = [], 0
    for a, b in promjena.reshape(-1, 2):
        niz += [int(a - q), int(b - a)]; q = b
    return niz


def zapis_dubine(P: dict, more: np.ndarray) -> dict:
    """Dubina h u metrima je 10 * (exp(bajt / 50) - 1), 255 je bez podatka."""
    h = P["h"][more]
    B = np.where(np.isnan(h), 255, np.clip(np.rint(50 * np.log1p(np.nan_to_num(np.maximum(h, 0)) / 10)), 0, 254)).astype(np.uint8)
    return {"izvor": "adriac", "lon0": LON0, "lat0": LAT0, "d": D, "nx": NX, "ny": NY, "more": pojasevi(more), "h": base64.b64encode(B.tobytes()).decode()}


def zapis(P: dict, more: np.ndarray, dan: str, sada: int) -> dict:
    """Jedan bajt po vrijednosti, samo čvorovi mora, redovi od juga ka sjeveru. Vidi „gusta mreža” u src/karta/polje.ts."""
    p = {}
    for k, (kk, o) in ZAPIS.items():
        B = np.clip(np.rint((P[k][:, more] - o) / kk), 0, 254).astype(np.int16)
        prvi = np.diff(B[:1], axis=1, prepend=0)
        p[k] = base64.b64encode(np.concatenate([prvi, np.diff(B, axis=0)]).astype(np.uint8).tobytes()).decode()
    return {"izvor": "adriac", "pokretanje": dan, "preuzeto": sada, "t0": P["t"][0], "korak": KORAK, "n": len(P["t"]),
            "lon0": LON0, "lat0": LAT0, "d": D, "nx": NX, "ny": NY, "more": pojasevi(more), "p": p}


def slika(P: dict, more: np.ndarray, kuda: Path) -> None:
    """Mala slika za brzu provjeru okom: boja je temperatura, bjelina brzina."""
    from PIL import Image
    m, b = np.where(more, P["m"][0], np.nan), np.where(more, np.hypot(P["cu"][0], P["cv"][0]), np.nan)
    lo, hi = np.nanpercentile(m, [2, 98])
    x = np.nan_to_num(np.clip((m - lo) / max(hi - lo, 0.5), 0, 1))
    boje = np.array([[106, 75, 232], [47, 116, 242], [31, 185, 234], [43, 217, 162], [169, 224, 75], [255, 210, 63], [255, 142, 43], [245, 69, 47]], float)
    rgb = np.stack([np.interp(x, np.linspace(0, 1, 8), boje[:, c]) for c in range(3)], -1)
    rgb *= (0.25 + 0.75 * np.nan_to_num(np.clip(b / 1.5, 0, 1)))[..., None]
    rgb[~more] = 12
    Image.fromarray(np.flipud(rgb).astype(np.uint8)).resize((NX * 3, round(NY * 3 * 1.37)), Image.BILINEAR).save(kuda)


def radi(x: argparse.Namespace, sada: dt.datetime) -> None:
    dan = "proba" if x.fajlovi else f"{posljednja(sada.date())}"
    if not x.fajlovi and dan <= x.vec_imam:
        javi(f"Prognoza od {dan} je već objavljena.")
        return
    P: dict = {}
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        # jedan po jedan: raspakovani fajlovi zajedno mogu imati preko 10 GB
        for i, obrada in enumerate((citaj_struju, dodaj_temperaturu)):
            f = x.fajlovi[i] if x.fajlovi else preuzmi(imena(dt.date.fromisoformat(dan))[i], Path(tmp))
            with netCDF4.Dataset(f) as ds:
                javi(f"--- {f.name}\n{opis(ds)}")
                if i == 0:
                    P = obrada(ds)
                else:
                    obrada(P, ds)
            if not x.fajlovi:
                f.unlink()
    more, s = provjeri(P)
    x.izlaz.mkdir(parents=True, exist_ok=True)
    (x.izlaz / "struje.json").write_text(json.dumps(zapis(P, more, dan, int(sada.timestamp())), separators=(",", ":")), encoding="utf-8")
    (x.izlaz / "stanje.json").write_text(json.dumps({"pokretanje": dan, "napravljeno": sada.strftime("%Y-%m-%dT%H:%M:%SZ"), **s}, ensure_ascii=False, indent=1), encoding="utf-8")
    if "h" in P:
        (x.izlaz / "dubina.json").write_text(json.dumps(zapis_dubine(P, more), separators=(",", ":")), encoding="utf-8")
    slika(P, more, x.izlaz / "slika.png")
    javi(f"Gotovo: struje.json, {(x.izlaz / 'struje.json').stat().st_size / 1e6:.2f} MB")


def main(arg: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--izlaz", type=Path, default=Path("izlaz"))
    a.add_argument("--fajlovi", type=Path, nargs=2, metavar=("STRUJA", "TEMPERATURA"))
    a.add_argument("--vec-imam", default="", help="datum prognoze koja je već objavljena (GGGG-MM-DD); tada se ne obrađuje ponovo")
    x, sada = a.parse_args(arg), dt.datetime.now(dt.timezone.utc)
    try:
        radi(x, sada)
    except NijeSpremno as e:
        javi("Nije spremno:", e)
        # čekanje je u redu dan ili dva; poslije toga greška, da GitHub pošalje mejl
        return 1 if x.vec_imam and x.vec_imam < f"{sada.date() - dt.timedelta(days=2)}" else 0
    except Greska as e:
        javi("GREŠKA:", e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
