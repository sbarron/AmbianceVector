# Origins

The dense rotation, Lloyd–Max tables, bit packing and direct scoring in this
project derive from AmbianceCLI's MIT-licensed src/local/turboQuantization.ts.
AmbianceCLI introduced its TurboQuant-inspired codec on 26 March 2026 in
[commit 27c82768](https://github.com/sbarron/AmbianceCLI/commit/27c82768786838871613e6f701ddf81f5cd48737).
It first shipped on npm that day in
[@jackjackstudios/ambiance-cli 0.4.1](https://www.npmjs.com/package/@jackjackstudios/ambiance-cli/v/0.4.1).
Ambiance Vector was extracted from a later revision of that source,
Git blob `1c5337ae61dd52093bf40b7d69a101e8d3485b42`.
LICENSE credits Jack-Jack Studios, LLC and retains the 2024 and 2026
copyright years for the inherited code and Ambiance Vector contributions.

[TurboQuant by Zandieh et al.](https://arxiv.org/abs/2504.19874) inspired this
implementation. It uses fixed Gaussian scalar codebooks and approximate
inner products. It omits the paper's QJL residual correction. This is an
independent project with no affiliation with the paper's authors.
