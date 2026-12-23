# Logs

`train_final.log`: the two summary lines at the end are wrong. They report
`Eval ppl: 2.83 -> 1.00` and `HELD-OUT ppl: 4.52 -> 1.00`. The last evaluation
in the same log, at step 180, is the real result: in-domain ppl **2.76**,
held-out ppl **4.24**.
