RETA benchmark is licensed under a Creative Commons Attribution 4.0 International License.

A proper citation of RETA is expected if you use it in your work. 

*** The released data includes the following 6 parts (WinRAR compressed files), please download the file you might need.

	- codes
		It contains our MATLAB codes for 
			(1) retinal image transformation and enhancement.
			(2) mat file creation code.
			(3) artificial pixel padding approach.

	- images
		It contains 81 colour fundus images, fundus masks and vessel masks. 
		There are 54 images for training and 27 images for testing.
		Vessel annotations of the test set are invisible to the public and it serves the purpose of online model validation and auditing.
		Please read more information about the online evaluation from https://reta-benchmark.org/evaluation/.
		
	- models
		It contains a vessel segmentation model trained on the training set of RETA and corresponding model inference code.
		Please refer to 'Usage of Vessel Segmentation Model.pdf' document before testing the provided segmentation model.
	
	- mats
		It contains 81 mat files. They are input files for our CARL software.
		Refer to the Table 2 of our RETA data descriptor for a brief introduction to the data structure.
		
	- software
		Executable CARL software (Demo version v0.26). 
		See document "Qucik Start with CARL Software.pdf" to get started.
		
	- supports
		It contains supplementary data to support the subjective and objective quality validation.
		It comprises of
			(1) image augmentation code (rotation and flip).
			(2) public datasets (resized 12 public vessel datasets).
			(3) subjective quality evaluation.
		
*** RETA Benchmark Citation



*** Acknowlegement
Original color fundus images are taken from https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid.

*** Contact
If you have any question related to RETA Benchmark, please send an email to
	Xingzheng Lyu (frankly@zju.edu.cn) or
	Sanyuan Zhang (syzhang@zju.edu.cn)
