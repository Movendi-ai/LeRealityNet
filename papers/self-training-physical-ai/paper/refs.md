# References

Checked on 27 Sep 2026 against publisher pages, arXiv and DBLP. Keys are the ones the draft cites.
Items marked **check** still need a detail confirmed before submission.

## Reality gap, sim-to-real, synthetic validation

- **[Jakobi1995]** Jakobi, N., Husbands, P., Harvey, I. Noise and the reality gap: the use of
  simulation in evolutionary robotics. *Advances in Artificial Life (ECAL 1995)*, LNCS 929,
  Springer, pp. 704-720. doi:10.1007/3-540-59496-5_337
- **[Tobin2017]** Tobin, J., Fong, R., Ray, A., Schneider, J., Zaremba, W., Abbeel, P. Domain
  randomization for transferring deep neural networks from simulation to the real world. *IROS
  2017*, pp. 23-30. doi:10.1109/IROS.2017.8202133
- **[Peng2018]** Peng, X. B., Andrychowicz, M., Zaremba, W., Abbeel, P. Sim-to-real transfer of
  robotic control with dynamics randomization. *ICRA 2018*, pp. 3803-3810.
  doi:10.1109/ICRA.2018.8460528
- **[Kadian2020]** Kadian, A., Truong, J., Gokaslan, A., et al. Sim2Real predictivity: does
  evaluation in simulation predict real-world performance? *IEEE Robotics and Automation Letters*
  5(4):6670-6677, 2020. doi:10.1109/LRA.2020.3013848, arXiv:1912.06321

## Digital twins

- **[Grieves2017]** Grieves, M., Vickers, J. Digital twin: mitigating unpredictable, undesirable
  emergent behavior in complex systems. In Kahlen, Flumerfelt, Alves (eds.), *Transdisciplinary
  Perspectives on Complex Systems*, Springer, 2017, pp. 85-113. doi:10.1007/978-3-319-38756-7_4
- **[Hua2022]** Hua, E. Y., Lazarova-Molnar, S., Francis, D. P. Validation of digital twins:
  challenges and opportunities. *Proc. Winter Simulation Conference 2022*, pp. 2900-2911.
  doi:10.1109/WSC57314.2022.10015420
- **[NASEM2024]** National Academies of Sciences, Engineering, and Medicine. *Foundational Research
  Gaps and Future Directions for Digital Twins.* National Academies Press, 2024.
  doi:10.17226/26894. **check:** that it covers verification, validation and uncertainty
  quantification (not yet read).
- **[Wright2020]** Wright, L., Davidson, S. How to tell the difference between a model and a
  digital twin. *Advanced Modeling and Simulation in Engineering Sciences* 7:13, 2020.
  doi:10.1186/s40323-020-00147-4. **check:** its discussion of fidelity before citing it for that.

## Learned physics and world models

- **[Battaglia2013]** Battaglia, P. W., Hamrick, J. B., Tenenbaum, J. B. Simulation as an engine of
  physical scene understanding. *PNAS* 110(45):18327-18332, 2013. doi:10.1073/pnas.1306572110
- **[Battaglia2016]** Battaglia, P., Pascanu, R., Lai, M., Rezende, D. J., Kavukcuoglu, K.
  Interaction networks for learning about objects, relations and physics. *NIPS 29*, 2016.
  arXiv:1612.00222
- **[SanchezGonzalez2020]** Sanchez-Gonzalez, A., Godwin, J., Pfaff, T., Ying, R., Leskovec, J.,
  Battaglia, P. W. Learning to simulate complex physics with graph networks. *ICML 2020*, PMLR
  119:8459-8468. arXiv:2002.09405
- **[Ha2018]** Ha, D., Schmidhuber, J. World models. arXiv:1803.10122, 2018. Conference version:
  Recurrent world models facilitate policy evolution. *NeurIPS 31*, 2018. arXiv:1809.01999
- **[Hafner2020]** Hafner, D., Lillicrap, T., Ba, J., Norouzi, M. Dream to control: learning
  behaviors by latent imagination. *ICLR 2020*. arXiv:1912.01603
- **[Bardes2024]** Bardes, A., Garrido, Q., Ponce, J., et al. Revisiting feature prediction for
  learning visual representations from video (V-JEPA). *Transactions on Machine Learning Research*,
  2024. arXiv:2404.08471
- **[NVIDIA2025]** NVIDIA, Agarwal, N., et al. Cosmos world foundation model platform for physical
  AI. arXiv:2501.03575, 2025.

## Hybrid models: known physics plus a learned remainder

- **[Ajay2018]** Ajay, A., Wu, J., Fazeli, N., et al. Augmenting physical simulators with
  stochastic neural networks: case study of planar pushing and bouncing. *IROS 2018*.
  arXiv:1808.03246. **check:** the DOI (10.1109/IROS.2018.8593995, IEEE Xplore 8593995).
- **[Zeng2020]** Zeng, A., Song, S., Lee, J., Rodriguez, A., Funkhouser, T. TossingBot: learning to
  throw arbitrary objects with residual physics. *IEEE Transactions on Robotics* 36(4):1307-1319,
  2020. doi:10.1109/TRO.2020.2988642
- **[Yin2021]** Yin, Y., Le Guen, V., Dona, J., et al. Augmenting physical models with deep
  networks for complex dynamics forecasting (APHYNITY). *ICLR 2021*. arXiv:2010.04456
- **[Rackauckas2020]** Rackauckas, C., Ma, Y., Martensen, J., et al. Universal differential
  equations for scientific machine learning. arXiv:2001.04385, 2020.
- **[Heiden2021]** Heiden, E., Millard, D., Coumans, E., Sheng, Y., Sukhatme, G. S. NeuralSim:
  augmenting differentiable simulators with neural networks. *ICRA 2021*, pp. 9474-9481.
  doi:10.1109/ICRA48506.2021.9560935

## Learning inside a filter, learning from one's own predictions

- **[Haarnoja2016]** Haarnoja, T., Ajay, A., Levine, S., Abbeel, P. Backprop KF: learning
  discriminative deterministic state estimators. *NIPS 2016*. arXiv:1605.07148
- **[Revach2022]** Revach, G., Shlezinger, N., Ni, X., Escoriza, A. L., van Sloun, R. J. G.,
  Eldar, Y. C. KalmanNet: neural network aided Kalman filtering for partially known dynamics. *IEEE
  Transactions on Signal Processing* 70:1532-1547, 2022. doi:10.1109/TSP.2022.3158588
- **[Agrawal2016]** Agrawal, P., Nair, A., Abbeel, P., Malik, J., Levine, S. Learning to poke by
  poking: experiential learning of intuitive physics. *NIPS 2016*. arXiv:1606.07419

## Adaptation at deployment, continual learning

- **[Sun2020]** Sun, Y., Wang, X., Liu, Z., Miller, J., Efros, A. A., Hardt, M. Test-time training
  with self-supervision for generalization under distribution shifts. *ICML 2020*.
  arXiv:1909.13231
- **[Wang2021]** Wang, D., Shelhamer, E., Liu, S., Olshausen, B., Darrell, T. Tent: fully test-time
  adaptation by entropy minimization. *ICLR 2021*. arXiv:2006.10726
- **[Kirkpatrick2017]** Kirkpatrick, J., Pascanu, R., Rabinowitz, N., et al. Overcoming
  catastrophic forgetting in neural networks. *PNAS* 114(13):3521-3526, 2017.
  doi:10.1073/pnas.1611835114
