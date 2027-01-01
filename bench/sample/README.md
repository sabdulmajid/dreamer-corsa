# Camera and control sample v1

This small development dataset contains eight decision windows from a fresh RISE Short replay on the LC26. Use `from bench.dataset import load_cases` at the repository root. The [protocol](../PROTOCOL.md) explains the time indices and how to regenerate the sample.

- [cases.json](cases.json) contains the source hashes, 32 sensor pairs and 31 past commands per context, candidate commands, resulting speed and yaw-rate labels, and any failure step. The top-level `sha256` identifies the full recording JSON passed to the physics runner. The full recording stays outside Git.
- [contexts.rgb.gz](contexts.rgb.gz) stores the 256 selected camera observations in case order, then time order. Decompress once with gzip. Each frame has 64 rows × 64 columns × 3 unsigned bytes in RGB order. There are no future frames.
- [hashes.json](hashes.json) contains the SHA-256 digests of both files. The [published scores](../results.json) pin the same pair.

The camera views are educational gameplay captures. LibreCorsa resized the entire native 1280 × 720 TV pod view to 64 × 64. We selected the windows and compressed the resulting RGB bytes without further image changes. We used the original short layout without modification.

## Credits and reuse

RISE Motordrome by Alp Yalay (LibreCorsa), [https://librecorsa.org](https://librecorsa.org). The circuit and this sample of rendered views are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Retain attribution and share adaptations on the same noncommercial terms. [Circuit license and third-party exceptions](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/public/tracks/rwanda_official/LICENSE.md)

The LC26 body by Qvist Designs and steering wheel by DeX use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Tyre art includes Purple Sector and Cxjovich. The foliage includes Acacia tree by evolveduk and Cliff Shrub For Terrain by Natural_Disbuster (lemedesign), both under CC BY 4.0. See the [foliage credits and changes](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/public/tracks/rwanda_official/scenery/credits.json) and [LibreCorsa asset credits](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/CREDITS.md). Original assets retain their own terms.
