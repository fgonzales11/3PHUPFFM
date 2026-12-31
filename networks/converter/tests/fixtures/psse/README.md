# PSS/E RAW test fixtures

Used by `networks/converter/tests/test_balanced.py`.

## Third-party files (unmodified)

From PowerModels.jl, `test/data/pti/`
(https://github.com/lanl-ansi/PowerModels.jl/tree/master/test/data/pti),
under the PowerModels.jl license reproduced below.

| File | What it exercises |
| --- | --- |
| `case14.raw` | IEEE 14-bus, RAW v33: quoted names with spaces, a locked switched shunt, off-nominal transformers. Same data as `pandapower.networks.case14()`. |
| `case30.raw` | 30-bus case saved with a solved state (bus VM/VA). |
| `case3.raw` | Doubled quote inside a quoted name (`'1'' DROP'`), fixed-Q units, solved state. |
| `case5.raw` | Out-of-range transformer codes (CW/CZ/CM = 0), phase shifts, magnetizing admittance, transformer status. |
| `two-terminal-hvdc_test.raw` | A two-terminal (LCC) DC line. |
| `vsc-hvdc_test.raw` | A VSC DC line. |

## Files derived from PowerModels.jl `case14.raw` (modified)

`case14_v30.raw`, `case14_v31.raw`, `case14_v32.raw`, `case14_v34.raw` and
`case14_v35.raw` are the PowerModels.jl `case14.raw` data rewritten by hand in
the record layouts of RAW versions 30, 31, 32, 34 and 35. They are modified
versions, not the files available from LANL. The electrical content is
unchanged; only the following was added or moved:

- the bus 9 shunt is a bus GL/BL in v30, a fixed shunt in v31 and a switched
  shunt elsewhere (discrete control, MODSW = 1, in v34);
- the bus 14 load is split into two loads with the same total;
- v34/v35: system-wide data, branch names and 12 ratings, an open system
  switching device between buses 12 and 13, and generator, load and
  transformer fields new in those versions;
- v35: `@!` header lines, double-quoted bus names and a substation block;
- v31 uses CRLF line endings.

All of them solve to `pandapower.networks.case14()`.

## PowerModels.jl license

```
Copyright (c) 2016, Los Alamos National Security, LLC
All rights reserved.
Copyright 2016. Los Alamos National Security, LLC. This software was produced
under U.S. Government contract DE-AC52-06NA25396 for Los Alamos National
Laboratory (LANL), which is operated by Los Alamos National Security, LLC for
the U.S. Department of Energy. The U.S. Government has rights to use,
reproduce, and distribute this software.  NEITHER THE GOVERNMENT NOR LOS ALAMOS
NATIONAL SECURITY, LLC MAKES ANY WARRANTY, EXPRESS OR IMPLIED, OR ASSUMES ANY
LIABILITY FOR THE USE OF THIS SOFTWARE.  If software is modified to produce
derivative works, such modified software should be clearly marked, so as not to
confuse it with the version available from LANL.

Additionally, redistribution and use in source and binary forms, with or
without modification, are permitted provided that the following conditions are
met:
1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
3. Neither the name of Los Alamos National Security, LLC, Los Alamos National
   Laboratory, LANL, the U.S. Government, nor the names of its contributors may
   be used to endorse or promote products derived from this software without
   specific prior written permission.
THIS SOFTWARE IS PROVIDED BY LOS ALAMOS NATIONAL SECURITY, LLC AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL LOS ALAMOS NATIONAL SECURITY, LLC OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING
IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY
OF SUCH DAMAGE.
```
