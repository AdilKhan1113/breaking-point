import { Tex } from "./Tex";

const r = String.raw;

export function HowItWorks({ onOpenExample }: { onOpenExample: (name: string) => void }) {
  return (
    <article className="page prose">
      <h1>How it works</h1>
      <p className="lede">
        Breaking Point applies <strong>fault-tree analysis</strong>, the reliability engineering used for aircraft,
        nuclear plants and power grids, to scientific arguments. It asks: what is the smallest set of studies that
        would have to be wrong for this conclusion to collapse, and how confident should we be overall?
      </p>

      <h2>1. An argument is a graph of gates</h2>
      <p>
        Studies sit at the bottom. Each has a trust score <Tex>{r`p_i`}</Tex>: the probability its finding holds.
        Claims combine what supports them with a gate: <b>AND</b> (needs all), <b>OR</b> (any one is enough) or{" "}
        <b>k-of-n</b> (at least k). The conclusion sits at the top. Writing <Tex>{r`x_i = 1`}</Tex> when study i
        holds, the whole graph defines one Boolean function, the <em>structure function</em>{" "}
        <Tex>{r`\varphi(x)`}</Tex>: 1 when the conclusion holds.
      </p>

      <h2>2. A worked example you can check by hand</h2>
      <p>
        Two independent lines of evidence. Each line needs both of its two studies, and every study is trusted at
        0.8. Either line is enough for the conclusion.
      </p>
      <Tex block>{r`P(\text{line}) = 0.8 \times 0.8 = 0.64`}</Tex>
      <Tex block>{r`P(\text{conclusion}) = 1 - (1 - 0.64)^2 = 1 - 0.36^2 = 0.8704`}</Tex>
      <p>
        The conclusion fails only if both lines fail, and a line fails if either of its studies does. So the
        smallest sets of studies whose failure brings it down (the <em>minimal cut sets</em>) are{" "}
        <Tex>{r`\{A_1,B_1\},\ \{A_1,B_2\},\ \{A_2,B_1\},\ \{A_2,B_2\}`}</Tex>. Each has two studies: the argument's{" "}
        <strong>breaking point is 2</strong>.
      </p>
      <p>
        <button type="button" className="btn" onClick={() => onOpenExample("textbook/two-lines")}>
          Open this example
        </button>
      </p>

      <h3>Now add a shared lab</h3>
      <p>
        Suppose A1 and B1 were run by the same lab, and there is a 10% chance of a lab-wide flaw (a broken analysis
        pipeline, say) that would break both. To compare fairly, each study must still hold with 0.8 overall, so
        its <em>own</em> reliability <Tex>{r`r`}</Tex> goes up to compensate:
      </p>
      <Tex block>{r`r \cdot (1 - s) = p \quad\Rightarrow\quad r = \frac{0.8}{0.9} \approx 0.889`}</Tex>
      <p>
        With probability 0.1 the flaw happens and both lines fall. Otherwise each line holds with{" "}
        <Tex>{r`0.8\,r \approx 0.711`}</Tex>:
      </p>
      <Tex block>{r`P = 0.9 \times \left[1 - (1 - 0.711)^2\right] \approx 0.8249`}</Tex>
      <p>
        Same trust in every study, yet confidence drops by 4.6 points, and the lab flaw on its own is now a cut set:
        the breaking point falls from 2 to <strong>1</strong>. Treating correlated studies as independent overstates
        confidence, because it assumes the redundancy is real.
      </p>
      <p>
        <button type="button" className="btn" onClick={() => onOpenExample("textbook/two-lines-shared-lab")}>
          Open the shared-lab version
        </button>
      </p>

      <h2>3. Why not just multiply?</h2>
      <p>
        Multiplying works for trees, but real arguments reuse evidence: one study can support two claims. Naive
        multiplication counts it twice. Breaking Point builds a <strong>binary decision diagram</strong> (BDD) of{" "}
        <Tex>{r`\varphi`}</Tex>, which shares every repeated sub-argument, and reads the exact probability off it with
        one rule per node (Shannon expansion):
      </p>
      <Tex block>{r`P(f) = p_v \, P(f \mid x_v = 1) + (1 - p_v)\, P(f \mid x_v = 0)`}</Tex>
      <p>
        The same diagram gives the minimal cut sets (Rauzy's minimal-solutions algorithm on the failure function),
        the minimal path sets (the least evidence that would guarantee the conclusion) and every importance measure.
        A second, independent method (MOCUS) and brute-force enumeration check it in the test suite.
      </p>

      <h2>4. Which study matters most?</h2>
      <p>
        For study i, let <Tex>{r`P_1`}</Tex> and <Tex>{r`P_0`}</Tex> be the probability the conclusion holds if the
        study is confirmed or refuted, and <Tex>{r`P`}</Tex> the probability now.
      </p>
      <table className="formulas">
        <tbody>
          <tr>
            <th>Birnbaum</th>
            <td>
              <Tex>{r`I_B = P_1 - P_0`}</Tex>
            </td>
            <td>How much the conclusion swings on this study</td>
          </tr>
          <tr>
            <th>Criticality</th>
            <td>
              <Tex>{r`I_C = I_B\, q_i / (1 - P)`}</Tex>
            </td>
            <td>Given the conclusion failed, how likely this study was the reason</td>
          </tr>
          <tr>
            <th>Fussell–Vesely</th>
            <td>
              <Tex>{r`P(\textstyle\bigcup_{C \ni i} C \text{ failed}) / (1 - P)`}</Tex>
            </td>
            <td>Share of failure risk involving this study</td>
          </tr>
          <tr>
            <th>Risk achievement worth</th>
            <td>
              <Tex>{r`(1 - P_0)/(1 - P)`}</Tex>
            </td>
            <td>How much worse things get if this study is proven wrong</td>
          </tr>
          <tr>
            <th>Risk reduction worth</th>
            <td>
              <Tex>{r`(1 - P)/(1 - P_1)`}</Tex>
            </td>
            <td>How much better things get if this study is confirmed</td>
          </tr>
          <tr>
            <th>Replication value</th>
            <td>
              <Tex>{r`2\,p_i\,(1 - p_i)\,|I_B|`}</Tex>
            </td>
            <td>Expected change in our confidence from finding out whether this study holds</td>
          </tr>
        </tbody>
      </table>
      <p>
        The replication value drives <strong>Replicate next</strong>. Since{" "}
        <Tex>{r`P = p\,P_1 + (1 - p)\,P_0`}</Tex>, learning the study holds moves P by{" "}
        <Tex>{r`(1-p)\,I_B`}</Tex> and learning it fails moves it by <Tex>{r`-p\,I_B`}</Tex>, so the expected size of
        the change is
      </p>
      <Tex block>{r`p\,(1-p)\,|I_B| + (1-p)\,p\,|I_B| = 2\,p\,(1-p)\,|I_B|.`}</Tex>
      <p>
        It is large for studies that are both uncertain (p near 0.5) and pivotal (large swing): exactly the ones a
        replication would teach us most about.
      </p>

      <h2>5. Shared flaws</h2>
      <p>
        Studies from the same lab, dataset or method can fail together. Each correlation group g has a shock
        probability <Tex>{r`s_g`}</Tex>: one flaw that breaks every study in the group. A study fails if its own
        finding fails or any of its groups is shocked, and its own reliability is calibrated so its overall trust
        is unchanged:
      </p>
      <Tex block>{r`r_i \prod_{g \ni i} (1 - s_g) = p_i \quad\Rightarrow\quad r_i = \frac{p_i}{\prod_{g \ni i}(1 - s_g)}`}</Tex>
      <p>
        This needs <Tex>{r`\prod_{g \ni i}(1 - s_g) \ge p_i`}</Tex>, which is why the sliders are capped. Each shock
        is just one more basic event in the diagram, so every algorithm above still applies exactly, and shocks can
        appear in cut sets on their own: one flaw in one dataset can be enough to bring a conclusion down.
      </p>
    </article>
  );
}
