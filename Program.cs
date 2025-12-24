using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using MathNet.Numerics;
using MathNet.Numerics.LinearAlgebra;
using MathNet.Numerics.Statistics;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace MLMathImageProcess
{
    class Program
    {
        static void Main(string[] args)
        {
            Console.WriteLine("=== ML Math Image Process Uygulaması ===");
            Console.WriteLine();

            // Matematik İşlemleri Örnekleri
            DemonstrateMathOperations();

            // ML Model Örneği
            DemonstrateMachineLearning();

            // Görüntü İşleme Örnekleri
            DemonstrateImageProcessing();

            Console.WriteLine("\n\nUygulama tamamlandı!");
        }

        static void DemonstrateMathOperations()
        {
            Console.WriteLine("--- Matematik İşlemleri ---");

            // 1. Matris İşlemleri
            Console.WriteLine("\n1. Matris İşlemleri:");
            var matrix1 = Matrix<double>.Build.Random(3, 3);
            var matrix2 = Matrix<double>.Build.Random(3, 3);
            var matrixSum = matrix1 + matrix2;
            var matrixProduct = matrix1 * matrix2;

            Console.WriteLine("Matris 1:");
            Console.WriteLine(matrix1);
            Console.WriteLine("\nMatris 2:");
            Console.WriteLine(matrix2);
            Console.WriteLine("\nToplam:");
            Console.WriteLine(matrixSum);
            Console.WriteLine("\nÇarpım:");
            Console.WriteLine(matrixProduct);

            // 2. İstatistiksel Hesaplamalar
            Console.WriteLine("\n2. İstatistiksel Hesaplamalar:");
            var data = new double[] { 12.5, 15.3, 18.7, 20.1, 14.2, 16.8, 19.4, 17.6 };
            var mean = data.Mean();
            var stdDev = data.StandardDeviation();
            var median = data.Median();
            var variance = data.Variance();

            Console.WriteLine($"Veri: [{string.Join(", ", data)}]");
            Console.WriteLine($"Ortalama: {mean:F2}");
            Console.WriteLine($"Standart Sapma: {stdDev:F2}");
            Console.WriteLine($"Medyan: {median:F2}");
            Console.WriteLine($"Varyans: {variance:F2}");

            // 3. Faktöriyel ve Kombinasyon
            Console.WriteLine("\n3. Kombinasyon ve Permütasyon:");
            var factorial5 = SpecialFunctions.Factorial(5);
            var combination = SpecialFunctions.Binomial(10, 3);
            Console.WriteLine($"5! = {factorial5}");
            Console.WriteLine($"C(10,3) = {combination}");

            // 4. Trigonometrik Fonksiyonlar
            Console.WriteLine("\n4. Trigonometrik Fonksiyonlar:");
            var angle = Math.PI / 4; // 45 derece
            Console.WriteLine($"Sin({angle:F2} rad) = {Math.Sin(angle):F4}");
            Console.WriteLine($"Cos({angle:F2} rad) = {Math.Cos(angle):F4}");
            Console.WriteLine($"Tan({angle:F2} rad) = {Math.Tan(angle):F4}");

            // 5. Lineer Denklem Çözümü
            Console.WriteLine("\n5. Lineer Denklem Çözümü (Ax = b):");
            var A = Matrix<double>.Build.DenseOfArray(new double[,] {
                { 3, 2, -1 },
                { 2, -2, 4 },
                { -1, 0.5, -1 }
            });
            var b = Vector<double>.Build.Dense(new double[] { 1, -2, 0 });
            var x = A.Solve(b);
            Console.WriteLine("x vektörü:");
            Console.WriteLine(x);
        }

        static void DemonstrateMachineLearning()
        {
            Console.WriteLine("\n\n--- Makine Öğrenmesi ---");

            try
            {
                // MLContext oluştur
                var mlContext = new MLContext(seed: 0);

                // Örnek veri oluştur (ev fiyat tahmini için basit veri)
                var sampleData = new List<HouseData>
                {
                    new HouseData { Size = 50, Rooms = 2, Price = 200000 },
                    new HouseData { Size = 75, Rooms = 3, Price = 280000 },
                    new HouseData { Size = 100, Rooms = 3, Price = 350000 },
                    new HouseData { Size = 120, Rooms = 4, Price = 420000 },
                    new HouseData { Size = 150, Rooms = 4, Price = 500000 },
                    new HouseData { Size = 80, Rooms = 3, Price = 300000 },
                    new HouseData { Size = 200, Rooms = 5, Price = 650000 },
                    new HouseData { Size = 90, Rooms = 3, Price = 320000 },
                };

                // IDataView'e dönüştür
                var dataView = mlContext.Data.LoadFromEnumerable(sampleData);

                // Pipeline oluştur
                var pipeline = mlContext.Transforms.Concatenate("Features", "Size", "Rooms")
                    .Append(mlContext.Regression.Trainers.Sdca(
                        labelColumnName: "Price",
                        maximumNumberOfIterations: 100));

                // Model eğit
                Console.WriteLine("Model eğitiliyor...");
                var model = pipeline.Fit(dataView);

                // Tahmin motoru oluştur
                var predictionEngine = mlContext.Model.CreatePredictionEngine<HouseData, HousePrediction>(model);

                // Test tahminleri
                Console.WriteLine("\nTahmin örnekleri:");
                var testHouse1 = new HouseData { Size = 110, Rooms = 3 };
                var prediction1 = predictionEngine.Predict(testHouse1);
                Console.WriteLine($"Ev: {testHouse1.Size}m², {testHouse1.Rooms} oda -> Tahmini Fiyat: ${prediction1.Price:F2}");

                var testHouse2 = new HouseData { Size = 180, Rooms = 4 };
                var prediction2 = predictionEngine.Predict(testHouse2);
                Console.WriteLine($"Ev: {testHouse2.Size}m², {testHouse2.Rooms} oda -> Tahmini Fiyat: ${prediction2.Price:F2}");

                // Model değerlendirme
                var metrics = mlContext.Regression.Evaluate(model.Transform(dataView), labelColumnName: "Price");
                Console.WriteLine($"\nModel Metrikleri:");
                Console.WriteLine($"R² (R-squared): {metrics.RSquared:F4}");
                Console.WriteLine($"RMSE (Root Mean Squared Error): {metrics.RootMeanSquaredError:F2}");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"ML işlemi sırasında hata: {ex.Message}");
            }
        }

        static void DemonstrateImageProcessing()
        {
            Console.WriteLine("\n\n--- Görüntü İşleme ve Matematik Analizi ---");

            // Platform kontrolü
            bool isWindows = RuntimeInformation.IsOSPlatform(OSPlatform.Windows);
            bool isMacOS = RuntimeInformation.IsOSPlatform(OSPlatform.OSX);
            bool isLinux = RuntimeInformation.IsOSPlatform(OSPlatform.Linux);

            Console.WriteLine($"Platform: {(isWindows ? "Windows" : isMacOS ? "macOS" : isLinux ? "Linux" : "Unknown")}");

            // macOS ve Linux'ta System.Drawing çalışmadığı için direkt simülasyon
            if (isMacOS || isLinux)
            {
                Console.WriteLine("\nNot: macOS/Linux'ta System.Drawing sınırlı olduğu için");
                Console.WriteLine("simüle edilmiş görüntü verisi üzerinde matematiksel analizler yapılacak.");
                Console.WriteLine("Gerçek görüntü dosyası yüklenemiyor, ancak tüm matematik işlemleri çalışıyor.\n");
                SimulateImageProcessing();
                return;
            }

            // Windows'ta gerçek görüntü işleme dene
            try
            {
                // Önce bir örnek görüntü oluştur
                CreateSampleImage();
                
                // Görüntüyü yükle ve matematiksel işlemler yap
                string imagePath = "sample_image.png";
                if (File.Exists(imagePath))
                {
                    Console.WriteLine($"\nGörüntü yükleniyor: {imagePath}");
                    using (var bitmap = new Bitmap(imagePath))
                    {
                        Console.WriteLine($"Yüklenen görüntü boyutu: {bitmap.Width}x{bitmap.Height} piksel");
                        
                        // Görüntü üzerinde matematiksel analizler
                        PerformImageMathAnalysis(bitmap);
                        
                        // Gri tonlamaya çevir ve matematik analizi
                        Console.WriteLine("\n--- Gri Tonlama İşlemi ---");
                        ConvertToGrayscaleWithMath(bitmap);
                    }
                }
                else
                {
                    Console.WriteLine("Görüntü dosyası bulunamadı. Simülasyon çalıştırılıyor...");
                    SimulateImageProcessing();
                }
            }
            catch (Exception ex)
            {
                Console.WriteLine($"Görüntü işleme hatası: {ex.Message}");
                Console.WriteLine("\nSimülasyon moduna geçiliyor...");
                SimulateImageProcessing();
            }
        }

        static void CreateSampleImage()
        {
            try
            {
                int width = 400;
                int height = 300;
                
                using (var bitmap = new Bitmap(width, height))
                {
                    using (var graphics = Graphics.FromImage(bitmap))
                    {
                        // Arka plan - gradyan efekti için
                        var random = new Random(42); // Sabit seed
                        for (int x = 0; x < width; x++)
                        {
                            for (int y = 0; y < height; y++)
                            {
                                // Gradyan efekti
                                int r = (x * 255 / width + random.Next(0, 30)) % 256;
                                int g = (y * 255 / height + random.Next(0, 30)) % 256;
                                int b = ((x + y) * 255 / (width + height) + random.Next(0, 30)) % 256;
                                bitmap.SetPixel(x, y, Color.FromArgb(r, g, b));
                            }
                        }

                        // Şekiller çiz
                        var pen = new Pen(Color.Red, 2);
                        var brush = new SolidBrush(Color.FromArgb(200, Color.Yellow));

                        // Dikdörtgen
                        graphics.FillRectangle(brush, 50, 50, 100, 80);
                        graphics.DrawRectangle(pen, 50, 50, 100, 80);

                        // Elips
                        graphics.FillEllipse(brush, 200, 50, 100, 80);
                        graphics.DrawEllipse(pen, 200, 50, 100, 80);

                        // Çizgi
                        graphics.DrawLine(pen, 50, 200, 350, 200);

                        // Metin
                        try
                        {
                            var font = new Font("Arial", 14);
                            graphics.DrawString("Math Image Analysis", font, Brushes.Black, 100, 230);
                        }
                        catch { }
                    }

                    // Görüntüyü kaydet
                    string imagePath = "sample_image.png";
                    bitmap.Save(imagePath, ImageFormat.Png);
                    Console.WriteLine($"Örnek görüntü oluşturuldu: {imagePath}");
                }
            }
            catch (Exception ex)
            {
                Console.WriteLine($"Görüntü oluşturma hatası: {ex.Message}");
                throw;
            }
        }

        static void PerformImageMathAnalysis(Bitmap bitmap)
        {
            Console.WriteLine("\n=== Görüntü Üzerinde Matematiksel Analizler ===");

            // 1. Renk Matrisi Oluşturma
            Console.WriteLine("\n1. Renk Matrisi Analizi:");
            int sampleSize = Math.Min(100, Math.Min(bitmap.Width, bitmap.Height));
            var redMatrix = new List<List<double>>();
            var greenMatrix = new List<List<double>>();
            var blueMatrix = new List<List<double>>();

            for (int x = 0; x < sampleSize; x++)
            {
                redMatrix.Add(new List<double>());
                greenMatrix.Add(new List<double>());
                blueMatrix.Add(new List<double>());
                for (int y = 0; y < sampleSize; y++)
                {
                    try
                    {
                        var pixel = bitmap.GetPixel(x, y);
                        redMatrix[x].Add(pixel.R);
                        greenMatrix[x].Add(pixel.G);
                        blueMatrix[x].Add(pixel.B);
                    }
                    catch
                    {
                        redMatrix[x].Add(0);
                        greenMatrix[x].Add(0);
                        blueMatrix[x].Add(0);
                    }
                }
            }

            Console.WriteLine($"   Matris boyutu: {sampleSize}x{sampleSize}");

            // 2. İstatistiksel Analiz
            Console.WriteLine("\n2. Renk İstatistiksel Analizi:");
            var allRed = redMatrix.SelectMany(row => row).ToList();
            var allGreen = greenMatrix.SelectMany(row => row).ToList();
            var allBlue = blueMatrix.SelectMany(row => row).ToList();

            Console.WriteLine($"   Kırmızı Kanal:");
            Console.WriteLine($"     Ortalama: {allRed.Average():F2}");
            Console.WriteLine($"     Standart Sapma: {allRed.StandardDeviation():F2}");
            Console.WriteLine($"     Minimum: {allRed.Min():F0}, Maksimum: {allRed.Max():F0}");
            Console.WriteLine($"     Medyan: {allRed.Median():F2}");

            Console.WriteLine($"   Yeşil Kanal:");
            Console.WriteLine($"     Ortalama: {allGreen.Average():F2}");
            Console.WriteLine($"     Standart Sapma: {allGreen.StandardDeviation():F2}");
            Console.WriteLine($"     Minimum: {allGreen.Min():F0}, Maksimum: {allGreen.Max():F0}");
            Console.WriteLine($"     Medyan: {allGreen.Median():F2}");

            Console.WriteLine($"   Mavi Kanal:");
            Console.WriteLine($"     Ortalama: {allBlue.Average():F2}");
            Console.WriteLine($"     Standart Sapma: {allBlue.StandardDeviation():F2}");
            Console.WriteLine($"     Minimum: {allBlue.Min():F0}, Maksimum: {allBlue.Max():F0}");
            Console.WriteLine($"     Medyan: {allBlue.Median():F2}");

            // 3. Matris İşlemleri (Küçük örnek)
            Console.WriteLine("\n3. Görüntü Matrisi Üzerinde İşlemler:");
            int smallSize = Math.Min(10, sampleSize);
            var redSmall = Matrix<double>.Build.DenseOfRows(
                redMatrix.Take(smallSize).Select(row => row.Take(smallSize))
            );
            var greenSmall = Matrix<double>.Build.DenseOfRows(
                greenMatrix.Take(smallSize).Select(row => row.Take(smallSize))
            );

            Console.WriteLine($"   Küçük örnek matris ({smallSize}x{smallSize}) - Kırmızı kanal:");
            Console.WriteLine($"   İlk 5x5 bölüm:");
            for (int i = 0; i < Math.Min(5, smallSize); i++)
            {
                var row = redSmall.Row(i).Take(5).Select(v => v.ToString("F0")).ToArray();
                Console.WriteLine($"     [{string.Join(", ", row)}]");
            }

            // Matris toplamı
            var combinedMatrix = redSmall + greenSmall;
            Console.WriteLine($"\n   Kırmızı + Yeşil matris toplamı (ilk değer): {combinedMatrix[0, 0]:F2}");

            // Matris çarpımı
            var productMatrix = redSmall * greenSmall.Transpose();
            Console.WriteLine($"   Kırmızı × Yeşil^T matris çarpımı (ilk değer): {productMatrix[0, 0]:F2}");

            // Determinant hesaplama (kare matris için)
            if (smallSize >= 3)
            {
                var square3x3 = redSmall.SubMatrix(0, 3, 0, 3);
                try
                {
                    double determinant = square3x3.Determinant();
                    Console.WriteLine($"   3x3 alt matris determinant: {determinant:F2}");
                }
                catch { }
            }

            // 4. Histogram Analizi
            Console.WriteLine("\n4. Histogram Analizi (Kırmızı Kanal):");
            var histogram = new int[256];
            foreach (var value in allRed)
            {
                int index = Math.Min(255, Math.Max(0, (int)value));
                histogram[index]++;
            }

            int maxFreq = histogram.Max();
            int maxIndex = Array.IndexOf(histogram, maxFreq);
            Console.WriteLine($"   En sık görülen değer: {maxIndex} (frekans: {maxFreq})");

            // 5. Korelasyon Analizi
            Console.WriteLine("\n5. Kanallar Arası Korelasyon:");
            double correlationRG = CalculateCorrelation(allRed, allGreen);
            double correlationRB = CalculateCorrelation(allRed, allBlue);
            double correlationGB = CalculateCorrelation(allGreen, allBlue);

            Console.WriteLine($"   Kırmızı-Yeşil korelasyon: {correlationRG:F4}");
            Console.WriteLine($"   Kırmızı-Mavi korelasyon: {correlationRB:F4}");
            Console.WriteLine($"   Yeşil-Mavi korelasyon: {correlationGB:F4}");
        }

        static double CalculateCorrelation(List<double> x, List<double> y)
        {
            if (x.Count != y.Count || x.Count == 0) return 0;

            double meanX = x.Average();
            double meanY = y.Average();

            double numerator = x.Zip(y, (a, b) => (a - meanX) * (b - meanY)).Sum();
            double denominator = Math.Sqrt(
                x.Sum(v => Math.Pow(v - meanX, 2)) * 
                y.Sum(v => Math.Pow(v - meanY, 2))
            );

            return denominator == 0 ? 0 : numerator / denominator;
        }

        static void ConvertToGrayscaleWithMath(Bitmap original)
        {
            try
            {
                using (var grayscale = new Bitmap(original.Width, original.Height))
                {
                    var grayValues = new List<double>();

                    for (int x = 0; x < original.Width; x++)
                    {
                        for (int y = 0; y < original.Height; y++)
                        {
                            try
                            {
                                var pixel = original.GetPixel(x, y);
                                // Gri tonlama formülü: 0.299*R + 0.587*G + 0.114*B
                                double grayValue = 0.299 * pixel.R + 0.587 * pixel.G + 0.114 * pixel.B;
                                int grayInt = Math.Min(255, Math.Max(0, (int)grayValue));
                                var grayPixel = Color.FromArgb(grayInt, grayInt, grayInt);
                                grayscale.SetPixel(x, y, grayPixel);
                                grayValues.Add(grayValue);
                            }
                            catch { }
                        }
                    }

                    string grayPath = "grayscale_image.png";
                    grayscale.Save(grayPath, ImageFormat.Png);
                    Console.WriteLine($"Gri tonlu görüntü kaydedildi: {grayPath}");

                    // Gri tonlu görüntü üzerinde istatistik
                    Console.WriteLine($"\nGri Tonlu Görüntü İstatistikleri:");
                    Console.WriteLine($"   Ortalama parlaklık: {grayValues.Average():F2}");
                    Console.WriteLine($"   Standart sapma: {grayValues.StandardDeviation():F2}");
                    Console.WriteLine($"   Minimum: {grayValues.Min():F0}, Maksimum: {grayValues.Max():F0}");
                    Console.WriteLine($"   Medyan: {grayValues.Median():F2}");
                }
            }
            catch (Exception ex)
            {
                Console.WriteLine($"Gri tonlama hatası: {ex.Message}");
            }
        }

        static void SimulateImageProcessing()
        {
            Console.WriteLine("\n=== Görüntü İşleme ve Matematik Analizi (Simülasyon) ===");
            Console.WriteLine("Not: macOS'ta System.Drawing sınırlı olduğu için simüle edilmiş görüntü kullanılıyor.");
            Console.WriteLine("Görüntü boyutu: 400x300 piksel");
            Console.WriteLine("Pixel Format: RGB32");
            
            // Daha gerçekçi bir görüntü simülasyonu (gradyan efekti)
            var random = new Random(42); // Sabit seed
            int sampleSize = 100;

            Console.WriteLine($"\n=== Görüntü Matrisi Oluşturuluyor ({sampleSize}x{sampleSize}) ===");
            
            // Renk matrisleri oluştur
            var redMatrix = new List<List<double>>();
            var greenMatrix = new List<List<double>>();
            var blueMatrix = new List<List<double>>();

            for (int x = 0; x < sampleSize; x++)
            {
                redMatrix.Add(new List<double>());
                greenMatrix.Add(new List<double>());
                blueMatrix.Add(new List<double>());
                for (int y = 0; y < sampleSize; y++)
                {
                    // Gradyan efekti simülasyonu
                    int r = (int)((x * 255.0 / sampleSize) + random.Next(-20, 20));
                    int g = (int)((y * 255.0 / sampleSize) + random.Next(-20, 20));
                    int b = (int)(((x + y) * 255.0 / (2 * sampleSize)) + random.Next(-20, 20));
                    
                    redMatrix[x].Add(Math.Max(0, Math.Min(255, r)));
                    greenMatrix[x].Add(Math.Max(0, Math.Min(255, g)));
                    blueMatrix[x].Add(Math.Max(0, Math.Min(255, b)));
                }
            }

            // 1. Renk İstatistikleri
            Console.WriteLine("\n1. Renk İstatistiksel Analizi:");
            var allRed = redMatrix.SelectMany(row => row).ToList();
            var allGreen = greenMatrix.SelectMany(row => row).ToList();
            var allBlue = blueMatrix.SelectMany(row => row).ToList();

            Console.WriteLine($"   Kırmızı Kanal ({allRed.Count} piksel):");
            Console.WriteLine($"     Ortalama: {allRed.Average():F2}");
            Console.WriteLine($"     Standart Sapma: {allRed.StandardDeviation():F2}");
            Console.WriteLine($"     Minimum: {allRed.Min():F0}, Maksimum: {allRed.Max():F0}");
            Console.WriteLine($"     Medyan: {allRed.Median():F2}");

            Console.WriteLine($"   Yeşil Kanal:");
            Console.WriteLine($"     Ortalama: {allGreen.Average():F2}");
            Console.WriteLine($"     Standart Sapma: {allGreen.StandardDeviation():F2}");
            Console.WriteLine($"     Minimum: {allGreen.Min():F0}, Maksimum: {allGreen.Max():F0}");
            Console.WriteLine($"     Medyan: {allGreen.Median():F2}");

            Console.WriteLine($"   Mavi Kanal:");
            Console.WriteLine($"     Ortalama: {allBlue.Average():F2}");
            Console.WriteLine($"     Standart Sapma: {allBlue.StandardDeviation():F2}");
            Console.WriteLine($"     Minimum: {allBlue.Min():F0}, Maksimum: {allBlue.Max():F0}");
            Console.WriteLine($"     Medyan: {allBlue.Median():F2}");

            // 2. Matris İşlemleri
            Console.WriteLine("\n2. Görüntü Matrisi Üzerinde Matematik İşlemleri:");
            int smallSize = 10;
            var redSmall = Matrix<double>.Build.DenseOfRows(
                redMatrix.Take(smallSize).Select(row => row.Take(smallSize))
            );
            var greenSmall = Matrix<double>.Build.DenseOfRows(
                greenMatrix.Take(smallSize).Select(row => row.Take(smallSize))
            );

            Console.WriteLine($"   Örnek Matris Boyutu: {smallSize}x{smallSize}");
            Console.WriteLine($"   Kırmızı Kanaldan İlk 5x5 Bölüm:");
            for (int i = 0; i < 5; i++)
            {
                var row = redSmall.Row(i).Take(5).Select(v => v.ToString("F0")).ToArray();
                Console.WriteLine($"     [{string.Join(", ", row)}]");
            }

            // Matris toplamı
            var combinedMatrix = redSmall + greenSmall;
            Console.WriteLine($"\n   Matris İşlemleri:");
            Console.WriteLine($"     Kırmızı + Yeşil (ilk değer): {combinedMatrix[0, 0]:F2}");
            
            // Matris çarpımı
            var productMatrix = redSmall * greenSmall.Transpose();
            Console.WriteLine($"     Kırmızı × Yeşil^T (ilk değer): {productMatrix[0, 0]:F2}");

            // Determinant
            if (smallSize >= 3)
            {
                var square3x3 = redSmall.SubMatrix(0, 3, 0, 3);
                try
                {
                    double determinant = square3x3.Determinant();
                    Console.WriteLine($"     3x3 alt matris determinant: {determinant:F2}");
                }
                catch { }
            }

            // 3. Korelasyon Analizi
            Console.WriteLine("\n3. Kanallar Arası Korelasyon Analizi:");
            double correlationRG = CalculateCorrelation(allRed, allGreen);
            double correlationRB = CalculateCorrelation(allRed, allBlue);
            double correlationGB = CalculateCorrelation(allGreen, allBlue);

            Console.WriteLine($"   Kırmızı-Yeşil korelasyon: {correlationRG:F4}");
            Console.WriteLine($"   Kırmızı-Mavi korelasyon: {correlationRB:F4}");
            Console.WriteLine($"   Yeşil-Mavi korelasyon: {correlationGB:F4}");

            // 4. Histogram Analizi
            Console.WriteLine("\n4. Histogram Analizi (Kırmızı Kanal):");
            var histogram = new int[256];
            foreach (var value in allRed)
            {
                int index = Math.Min(255, Math.Max(0, (int)value));
                histogram[index]++;
            }

            int maxFreq = histogram.Max();
            int maxIndex = Array.IndexOf(histogram, maxFreq);
            Console.WriteLine($"   En sık görülen değer: {maxIndex} (frekans: {maxFreq})");

            // 5. Gri Tonlama
            Console.WriteLine("\n5. Gri Tonlama İşlemi ve Analizi:");
            var grayValues = allRed.Zip(allGreen, (r, g) => 0.299 * r + 0.587 * g)
                .Zip(allBlue, (rg, b) => rg + 0.114 * b).ToList();

            Console.WriteLine($"   Gri tonlama formülü: 0.299*R + 0.587*G + 0.114*B");
            Console.WriteLine($"   Ortalama parlaklık: {grayValues.Average():F2}");
            Console.WriteLine($"   Standart sapma: {grayValues.StandardDeviation():F2}");
            Console.WriteLine($"   Minimum: {grayValues.Min():F0}, Maksimum: {grayValues.Max():F0}");
            Console.WriteLine($"   Medyan: {grayValues.Median():F2}");
            
            Console.WriteLine("\n✓ Tüm matematiksel analizler tamamlandı!");
        }

    }

    // ML Model için veri sınıfları
    public class HouseData
    {
        [LoadColumn(0)]
        public float Size;

        [LoadColumn(1)]
        public float Rooms;

        [LoadColumn(2)]
        public float Price;
    }

    public class HousePrediction
    {
        [ColumnName("Score")]
        public float Price;
    }
}
