"""Provjera na izmišljenim fajlovima s poznatom strujom, u svim oblicima u kojima model može da je zapiše.
Pokretanje: python -m unittest -v"""
import base64
import contextlib
import datetime as dt
import io
import json
import tempfile
import unittest
from pathlib import Path

import netCDF4
import numpy as np

import struje

POC = dt.datetime(2026, 12, 23)
R = np.radians


def tok(lon, lat, h):
    """Poznata struja u m/s ka istoku i ka sjeveru: veliki vrtlog koji se s vremenom okreće, i temperatura."""
    a = 0.25 * np.sin(R(60 * (lon - 12))) + 0.004 * h
    b = -0.18 * np.cos(R(50 * (lat - 40))) - 0.05 * np.sin(R(40 * (lon - 13)))
    return a, b, 13 + 0.7 * (lon - 12) - 0.35 * (lat - 40) + 0.01 * h


# grubo more: pravougaonik koji pokriva tačke koje skripta provjerava, uz kopno na tri mjesta
def kopno(lon, lat):
    k = np.abs(lon - 16 - (43 - lat) * 1.05) > 1.7
    for x, y in ((13.0, 43.0), (17.5, 44.0), (16.2, 45.2)):
        k = k | (np.hypot(lon - x, lat - y) < 0.15)
    return k


def napravi(put: Path, vrsta: str, ugao: float = 0.0, sati: int = 73, **o) -> tuple[Path, Path]:
    """vrsta: adriac (kakav je pravi fajl), roms (razmaknuta mreža), pravilna (lon/lat)."""
    fc, ft = put / f"cur_{vrsta}.nc", put / f"temp_{vrsta}.nc"
    N, KOR = 4, 3   # slojeva po dubini; radi brzine su upisani samo sati djeljivi sa 3
    h = np.arange(o.get("od", 0), sati, KOR)
    if vrsta == "adriac":   # zaglavlje pravog fajla od 22. 12. 2026: sati od 1 do 72, sve u istim čvorovima
        x, y = np.meshgrid(np.arange(250) * 0.03 - 3.75, np.arange(420) * 0.02 - 4.2)
        lon, lat = 16 + (x * 0.7 - y * 0.72) / np.cos(R(43)), 43 + x * 0.72 + y * 0.7
        for f, imena in ((fc, ("u_eastward", "v_northward")), (ft, ("temp",))):
            with netCDF4.Dataset(f, "w", format="NETCDF3_CLASSIC") as q:
                for a, b in (("s_rho", N), ("eta_rho", 420), ("xi_rho", 250), ("ocean_time", 24)):
                    q.createDimension(a, b)
                q.createVariable("Cs_r", "f8", ("s_rho",))[:] = -((1 - (np.arange(N) + 0.5) / N) ** 2)
                q.createVariable("s_rho", "f8", ("s_rho",))[:] = (np.arange(N) + 0.5) / N - 1
                q.createVariable("h", "f8", ("eta_rho", "xi_rho"))[:] = 20 + 100 * np.abs(lon - 12)
                q.createVariable("lat_rho", "f8", ("eta_rho", "xi_rho"))[:] = lat
                q.createVariable("lon_rho", "f8", ("eta_rho", "xi_rho"))[:] = lon
                t = q.createVariable("ocean_time", "f8", ("ocean_time",)); t.units = "seconds since 1968-05-23 00:00:00"; t.calendar = "gregorian_proleptic"
                sati_ = np.arange(3, 73, 3); t[:] = (POC - dt.datetime(1968, 5, 23)).total_seconds() + sati_ * 3600.0
                q.createVariable("zeta", "f4", ("ocean_time", "eta_rho", "xi_rho"), fill_value=1e37)[:] = 0
                for i, k in enumerate(imena):
                    X = q.createVariable(k, "f4", ("ocean_time", "s_rho", "eta_rho", "xi_rho"), fill_value=1e37)
                    for j, hh in enumerate(sati_):
                        a = np.ma.masked_where(kopno(lon, lat), tok(lon, lat, hh)[i if k != "temp" else 2])
                        for z in range(N):
                            X[j, z] = a * (1 if z == N - 1 else -0.5 if k != "temp" else 0.5)
        return fc, ft
    if vrsta == "roms":
        d, c, s = 0.02, np.cos(R(ugao)), np.sin(R(ugao))
        n = 480
        x, y = np.meshgrid(np.arange(n) * d - n * d / 2, np.arange(n) * d - n * d / 2)
        mreza = lambda px, py: (16 + (px * c - py * s) / np.cos(R(43)), 43 + px * s + py * c)
        ug = lambda la: np.arctan2(s, c * np.cos(R(la)) / np.cos(R(43)))   # stvarni ugao ose x prema istoku, malo drugačiji na svakoj širini
        lon, lat = mreza(x, y)
        lonu, latu = mreza((x[:, 1:] + x[:, :-1]) / 2, y[:, 1:])
        lonv, latv = mreza(x[1:], (y[1:] + y[:-1]) / 2)
        with netCDF4.Dataset(fc, "w", format=o.get("format", "NETCDF4")) as q, netCDF4.Dataset(ft, "w", format=o.get("format", "NETCDF4")) as w:
            for f in (q, w):
                for a, b in (("ocean_time", None), ("s_rho", N), ("eta_rho", n), ("xi_rho", n), ("eta_u", n), ("xi_u", n - 1), ("eta_v", n - 1), ("xi_v", n)):
                    f.createDimension(a, b)
                t = f.createVariable("ocean_time", "f8", ("ocean_time",)); t.units = "seconds since 1968-05-23 00:00:00"; t.calendar = "gregorian_proleptic"
                t[:] = (POC - dt.datetime(1968, 5, 23)).total_seconds() + h * 3600.0
                if o.get("dubina", True):
                    f.createVariable("s_rho", "f8", ("s_rho",))[:] = (np.arange(N) + 0.5) / N - 1
            for k, a, dim in (("lon_u", lonu, "u"), ("lat_u", latu, "u"), ("lon_v", lonv, "v"), ("lat_v", latv, "v")):
                q.createVariable(k, "f8", (f"eta_{dim}", f"xi_{dim}"))[:] = a
            if o.get("angle"):
                q.createVariable("angle", "f8", ("eta_rho", "xi_rho"))[:] = ug(lat)
            for k, a in (("lon_rho", lon), ("lat_rho", lat)):
                w.createVariable(k, "f8", ("eta_rho", "xi_rho"))[:] = a
            U = q.createVariable("u", "f4", ("ocean_time", "s_rho", "eta_u", "xi_u"), fill_value=1e37); U.coordinates = "lon_u lat_u s_rho ocean_time"
            V = q.createVariable("v", "f4", ("ocean_time", "s_rho", "eta_v", "xi_v"), fill_value=1e37); V.coordinates = "lon_v lat_v s_rho ocean_time"
            T = w.createVariable("temp", "f4", ("ocean_time", "s_rho", "eta_rho", "xi_rho"), fill_value=1e37); T.coordinates = "lon_rho lat_rho s_rho ocean_time"
            for i, hh in enumerate(h):
                e, n_, _ = tok(lonu, latu, hh); u = np.ma.masked_where(kopno(lonu, latu), e * np.cos(ug(latu)) + n_ * np.sin(ug(latu)))
                e, n_, _ = tok(lonv, latv, hh); v = np.ma.masked_where(kopno(lonv, latv), -e * np.sin(ug(latv)) + n_ * np.cos(ug(latv)))
                m = np.ma.masked_where(kopno(lon, lat), tok(lon, lat, hh)[2])
                for z in range(N):   # u dubini je sve drugačije, da se vidi ako se uzme pogrešan sloj
                    f = 1 if z == N - 1 else -0.5
                    U[i, z], V[i, z], T[i, z] = u * f, v * f, m * (1 if f == 1 else 0.5)
        return fc, ft
    lo, la = np.arange(12, 20.001, 0.01), np.arange(40, 46.001, 0.01)
    lon, lat = np.meshgrid(lo, la)
    for f, imena in ((fc, ("uo", "vo")), (ft, ("thetao",))):
        with netCDF4.Dataset(f, "w") as q:
            for a, b in (("time", None), ("depth", N), ("latitude", len(la)), ("longitude", len(lo))):
                q.createDimension(a, b)
            t = q.createVariable("time", "f8", ("time",)); t.units = "hours since 2026-12-23 00:00:00"; t[:] = h
            q.createVariable("depth", "f4", ("depth",))[:] = [0.5, 5, 20, 100]
            q.createVariable("longitude", "f4", ("longitude",))[:] = lo; q.createVariable("latitude", "f4", ("latitude",))[:] = la
            for k in imena:
                X = q.createVariable(k, "f4", ("time", "depth", "latitude", "longitude"), fill_value=-9999.0)
                if k == "thetao":
                    X.units = "K"
                for i, hh in enumerate(h):
                    a = tok(lon, lat, hh)[{"uo": 0, "vo": 1, "thetao": 2}[k]] + (273.15 if k == "thetao" else 0)
                    for z in range(N):
                        X[i, z] = np.ma.masked_where(kopno(lon, lat), a * (1 if z == 0 else -1 if k != "thetao" else 1.02))
    return fc, ft


def procitaj(f: Path) -> tuple[dict, dict, np.ndarray]:
    """Vrati zapis u brojeve, nezavisno od skripte: isto što radi telefon."""
    x = json.loads(f.read_text())
    q, idx = 0, []
    for a, b in zip(x["more"][::2], x["more"][1::2]):
        q += a; idx += range(q, q + b); q += b
    idx = np.array(idx); n = len(idx); P = {}
    for k, (kk, o) in {"cu": (0.036, -4.572), "cv": (0.036, -4.572), "m": (0.125, 0)}.items():
        b = np.frombuffer(base64.b64decode(x["p"][k]), np.uint8).reshape(x["n"], n).astype(np.int64)
        b[0] = np.cumsum(b[0]); P[k] = (np.cumsum(b, axis=0) % 256) * kk + o
    return x, P, idx


class Obrada(unittest.TestCase):
    def uradi(self, vrsta, **o):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as z:
            A, B = napravi(Path(d), vrsta, **o)
            kod = struje.main(["--fajlovi", str(A), str(B), "--izlaz", d + "/izlaz"])
            self.dubina = json.loads((Path(d) / "izlaz/dubina.json").read_text()) if (Path(d) / "izlaz/dubina.json").exists() else None
            return kod, z.getvalue(), procitaj(Path(d) / "izlaz/struje.json") if kod == 0 else None

    def poredi(self, r, koraka=25):
        kod, ispis, van = r
        self.assertEqual(kod, 0, ispis)
        x, P, idx = van
        self.assertEqual((x["n"], x["korak"], x["t0"] % 10800), (koraka, 10800, 0))
        lon, lat = x["lon0"] + (idx % x["nx"]) * x["d"], x["lat0"] + (idx // x["nx"]) * x["d"]
        unutra = np.ones(len(idx), bool)   # uz samu obalu prosjek ćelije nije u njenoj sredini
        for a, b in ((0.04, 0), (-0.04, 0), (0, 0.04), (0, -0.04)):
            unutra &= ~kopno(lon + a, lat + b)
        self.assertGreater(unutra.mean(), 0.9)
        for i in (0, x["n"] // 2, x["n"] - 1):
            h = (x["t0"] - dt.datetime(2026, 12, 23, tzinfo=dt.timezone.utc).timestamp()) / 3600 + 3 * i
            e, n, m = tok(lon, lat, h)
            for k, pravo, dozvoljeno in (("cu", e * 3.6, 0.035), ("cv", n * 3.6, 0.035), ("m", m, 0.09)):
                self.assertLess(np.abs(P[k][i] - pravo)[unutra].max(), dozvoljeno, f"{k}, korak {i}\n{ispis}")

    def test_kao_pravi_fajl(self):
        r = self.uradi("adriac")
        self.poredi(r, koraka=24)
        x, _, idx = r[2]
        self.assertEqual(self.dubina["more"], x["more"])
        h = 10 * np.expm1(np.frombuffer(base64.b64decode(self.dubina["h"]), np.uint8) / 50)
        self.assertLess(np.abs(h / (20 + 100 * np.abs(x["lon0"] + (idx % x["nx"]) * x["d"] - 12)) - 1).max(), 0.12)

    def test_roms_okrenuta_mreza(self):
        self.poredi(self.uradi("roms", ugao=-38, angle=True))

    def test_roms_bez_polja_angle(self):
        self.poredi(self.uradi("roms", ugao=27))

    def test_roms_stari_format_bez_dubina(self):
        self.poredi(self.uradi("roms", ugao=0, format="NETCDF3_64BIT_OFFSET", dubina=False))

    def test_pravilna_mreza_u_kelvinima(self):
        self.poredi(self.uradi("pravilna"))

    def test_kraca_prognoza(self):
        self.poredi(self.uradi("pravilna", od=3), koraka=24)

    def test_prekratka_prognoza_staje(self):
        kod, ispis, _ = self.uradi("pravilna", sati=30)
        self.assertEqual(kod, 1); self.assertIn("bar 16 koraka", ispis)

    def test_pogresna_velicina_staje(self):
        pravi = globals()["tok"]
        try:
            globals()["tok"] = lambda a, b, h: tuple(q * f for q, f in zip(pravi(a, b, h), (100, 100, 1)))   # cm/s umjesto m/s
            kod, ispis, _ = self.uradi("pravilna")
        finally:
            globals()["tok"] = pravi
        self.assertEqual(kod, 1); self.assertIn("brzina", ispis)


class Raspored(unittest.TestCase):
    def test_cekanje_i_uzbuna(self):
        pravi = struje.posljednja

        def nema(_):
            raise struje.NijeSpremno("proba")
        struje.posljednja = nema
        try:
            danas = dt.datetime.now(dt.timezone.utc).date()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(struje.main(["--vec-imam", f"{danas - dt.timedelta(days=1)}"]), 0)
                self.assertEqual(struje.main(["--vec-imam", f"{danas - dt.timedelta(days=4)}"]), 1)
                self.assertEqual(struje.main([]), 0)
        finally:
            struje.posljednja = pravi


if __name__ == "__main__":
    unittest.main()
