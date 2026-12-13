# Third-party notices

## Demo gallery

The gallery is distributed separately from the engine package. The engine's MIT license does not grant rights to third-party demo assets.

- **The Light of Terra** is adapted from [The Light](https://the-light.m01-lab.workers.dev/) by [Mariusz Mitkow](https://x.com/MariuszMitkow). The files in `examples/gallery/labs/light/reference/` include ports of the original camera, configuration, noise, orb motion and particle initialization. RealityFork adapted the scene for Terra and added music synchronization. RealityFork created *Neuroglitch Protocol* with Suno.
- **Global Illumination** includes [Sponza](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Sponza), © 2016 Crytek. The [upstream license notice](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/Sponza/LICENSE.md) distinguishes the CRYENGINE terms for the scene files from the CC BY 4.0 metadata.

See `examples/gallery/credits.html` in the repository for the complete gallery credits.

## watlas / xatlas

The static GI UV unwrapper uses [watlas](https://github.com/toji/watlas), a WebAssembly wrapper around [xatlas](https://github.com/jpcy/xatlas).

MIT License

Copyright (c) 2025 Brandon Jones (watlas wrapper)  
Copyright (c) 2018-2020 Jonathan Young (xatlas)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## web-gi

The camera reprojection and history rejection in
`src/terra/gi/screen/screen-diffuse-reprojected-temporal-owner.ts` are adapted in part
from `src/gi/shaders/denoise-temporal.wgsl` in
[nemolize/web-gi](https://github.com/nemolize/web-gi/tree/eaffeef8550f06e9d9531c8fb07992f8d825d40d),
revision `eaffeef8550f06e9d9531c8fb07992f8d825d40d`.

MIT License

Copyright (c) 2026 Masaru Nemoto

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
