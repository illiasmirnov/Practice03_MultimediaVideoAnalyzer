using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading.Tasks;
using System.Windows.Forms;

using Core = global::LibVLCSharp.Shared.Core;
using LibVLC = global::LibVLCSharp.Shared.LibVLC;
using FromType = global::LibVLCSharp.Shared.FromType;

using global::Microsoft.ML.OnnxRuntime;
using global::Microsoft.ML.OnnxRuntime.Tensors;

using VideoPlayer = global::LibVLCSharp.Shared.MediaPlayer;
using VideoMedia = global::LibVLCSharp.Shared.Media;

namespace MultimediaVideoAnalyzer
{
    public partial class Form1 : Form
    {
        // ==========================================
        // Основные параметры видео
        // ==========================================

        private const int VideoWidth = 640;
        private const int VideoHeight = 360;

        private const int ModelSize = 640;

        private const int PaddingY =
            (ModelSize - VideoHeight) / 2;

        private const int FrameSize =
            VideoWidth * VideoHeight * 4;

        // ==========================================
        // Видеоплеер
        // ==========================================

        private LibVLC? libVLC;

        private VideoPlayer? player;

        private VideoMedia? media;

        private readonly object frameLock =
            new object();

        private readonly byte[] videoFrame =
            new byte[FrameSize];

        private bool frameAvailable = false;

        private bool videoPaused = false;

        private bool isSeeking = false;

        private bool videoStopped = true;

        private volatile bool isClosing = false;

        private volatile bool playbackError = false;

        private volatile bool playbackEnded = false;

        private bool allowClose = false;

        // ==========================================
        // Таймер обновления интерфейса
        // ==========================================

        private readonly System.Windows.Forms.Timer uiTimer =
            new System.Windows.Forms.Timer
            {
                Interval = 40
            };

        // ==========================================
        // Нейронная сеть YOLO
        // ==========================================

        private InferenceSession? session;

        private readonly string modelPath =
            Path.Combine(
                AppContext.BaseDirectory,
                "yolov8n.onnx"
            );

        private bool analysisEnabled = false;

        private int analysisInterval = 1;

        private int analysisVersion = 0;

        private long nextAnalysis = 0;

        private long boxesUntil = 0;

        private Task pending =
            Task.CompletedTask;

        // ==========================================
        // Результаты распознавания
        // ==========================================

        private List<Detection> detections =
            new List<Detection>();

        private string currentAdvertisement = "";

        // ==========================================
        // Структура распознанного объекта
        // ==========================================

        private sealed record Detection(
            int ClassId,
            float Confidence,
            Rectangle Bounds
        );

        // ==========================================
        // Названия распознаваемых объектов
        // 80 классов COCO
        // ==========================================

        private static readonly string[] objectNames =
        {
            "Людина",
            "Велосипед",
            "Автомобіль",
            "Мотоцикл",
            "Літак",
            "Автобус",
            "Потяг",
            "Вантажівка",
            "Човен",
            "Світлофор",

            "Пожежний гідрант",
            "Знак STOP",
            "Паркомат",
            "Лавка",
            "Птах",
            "Кіт",
            "Собака",
            "Кінь",
            "Вівця",
            "Корова",

            "Слон",
            "Ведмідь",
            "Зебра",
            "Жирафа",
            "Рюкзак",
            "Парасолька",
            "Сумка",
            "Краватка",
            "Валіза",
            "Фризбі",

            "Лижі",
            "Сноуборд",
            "М'яч",
            "Повітряний змій",
            "Бейсбольна бита",
            "Бейсбольна рукавичка",
            "Скейтборд",
            "Дошка для серфінгу",
            "Тенісна ракетка",
            "Пляшка",

            "Келих",
            "Чашка",
            "Виделка",
            "Ніж",
            "Ложка",
            "Миска",
            "Банан",
            "Яблуко",
            "Сендвіч",
            "Апельсин",

            "Броколі",
            "Морква",
            "Хот-дог",
            "Піца",
            "Пончик",
            "Торт",
            "Стілець",
            "Диван",
            "Кімнатна рослина",
            "Ліжко",

            "Обідній стіл",
            "Унітаз",
            "Телевізор",
            "Ноутбук",
            "Комп'ютерна миша",
            "Пульт",
            "Клавіатура",
            "Мобільний телефон",
            "Мікрохвильова піч",
            "Духовка",

            "Тостер",
            "Раковина",
            "Холодильник",
            "Книга",
            "Годинник",
            "Ваза",
            "Ножиці",
            "Плюшевий ведмедик",
            "Фен",
            "Зубна щітка"
        };

        // ==========================================
        // Конструктор главной формы
        // ==========================================

        public Form1()
        {
            InitializeComponent();

            ConfigureInterface();

            ConfigureEvents();

            InitializePlayer();

            uiTimer.Start();
        }

        // ==========================================
        // Начальная настройка интерфейса
        // ==========================================

        private void ConfigureInterface()
        {
            Text = "Аналізатор відеоконтенту";

            textBox1.Clear();

            textBox2.Text = "1";

            checkBox1.Checked = true;

            // Настройка перемотки

            trackBar1.SetRange(0, 1000);

            trackBar1.Value = 0;

            trackBar1.LargeChange = 10;

            trackBar1.Enabled = false;

            // Настройка громкости

            trackBar2.SetRange(0, 100);

            trackBar2.Value = 75;

            trackBar2.LargeChange = 5;

            // Настройка порога уверенности

            trackBar3.SetRange(1, 100);

            trackBar3.Value = 60;

            trackBar3.LargeChange = 5;

            // Общая настройка ползунков

            foreach (var bar in new[]
            {
                trackBar1,
                trackBar2,
                trackBar3
            })
            {
                bar.SmallChange = 1;

                bar.TickStyle = TickStyle.None;
            }

            // Настройка PictureBox

            pictureBox1.SizeMode =
                PictureBoxSizeMode.Zoom;

            pictureBox2.SizeMode =
                PictureBoxSizeMode.Zoom;

            pictureBox1.BackColor =
                Color.White;

            pictureBox2.BackColor =
                Color.White;

            // Функциональные Label

            label1.Text = "00:00 / 00:00";

            label2.Text = "75%";

            label3.Text = "60%";

            ResetAdvertisement();

            label6.Text = "Очікування виконання…";

            ConfigureTable();
        }

        // ==========================================
        // Настройка DataGridView
        // ==========================================

        private void ConfigureTable()
        {
            var grid = dataGridView1;

            grid.DataSource = null;

            grid.AllowUserToAddRows = false;

            grid.AllowUserToDeleteRows = false;

            grid.AllowUserToResizeRows = false;

            grid.AllowUserToResizeColumns = false;

            grid.ReadOnly = true;

            grid.MultiSelect = false;

            grid.RowHeadersVisible = false;

            grid.BackgroundColor = Color.White;

            grid.GridColor = Color.Gray;

            grid.AutoSizeColumnsMode =
                DataGridViewAutoSizeColumnsMode.Fill;

            grid.AutoSizeRowsMode =
                DataGridViewAutoSizeRowsMode.None;

            grid.SelectionMode =
                DataGridViewSelectionMode.FullRowSelect;

            grid.ScrollBars =
                ScrollBars.Vertical;

            grid.ColumnHeadersHeightSizeMode =
                DataGridViewColumnHeadersHeightSizeMode
                    .DisableResizing;

            grid.ColumnHeadersHeight = 35;

            grid.RowTemplate.Height = 30;

            grid.DefaultCellStyle.Alignment =
                DataGridViewContentAlignment.MiddleCenter;

            grid.ColumnHeadersDefaultCellStyle.Alignment =
                DataGridViewContentAlignment.MiddleCenter;

            // Порядок столбцов согласно интерфейсу

            string[] headers =
            {
                "Час",
                "Категорія",
                "Об'єкт",
                "Кількість",
                "Впевненість"
            };

            // Проверка количества столбцов

            if (grid.Columns.Count != headers.Length)
            {
                grid.Columns.Clear();

                for (int i = 0; i < headers.Length; i++)
                {
                    grid.Columns.Add(
                        $"Column{i + 1}",
                        headers[i]
                    );
                }
            }

            // Настройка существующих столбцов

            for (int i = 0; i < headers.Length; i++)
            {
                var column = grid.Columns[i];

                column.HeaderText = headers[i];

                column.DisplayIndex = i;

                column.FillWeight = 100;

                column.AutoSizeMode =
                    DataGridViewAutoSizeColumnMode.Fill;

                column.SortMode =
                    DataGridViewColumnSortMode.NotSortable;
            }
        }

        // ==========================================
        // Подключение событий
        // ==========================================

        private void ConfigureEvents()
        {
            Button[] buttons =
            {
                button1,
                button2,
                button3,
                button4,
                button5,
                button6,
                button7,
                button8,
                button9
            };

            EventHandler[] handlers =
            {
                button1_Click,
                button2_Click,
                button3_Click,
                button4_Click,
                button5_Click,
                button6_Click,
                button7_Click,
                button8_Click,
                button9_Click
            };

            // Исключение повторного подключения событий

            for (int i = 0; i < buttons.Length; i++)
            {
                buttons[i].Click -= handlers[i];

                buttons[i].Click += handlers[i];
            }

            trackBar1.Scroll -= trackBar1_Scroll;
            trackBar2.Scroll -= trackBar2_Scroll;
            trackBar3.Scroll -= trackBar3_Scroll;

            trackBar1.Scroll += trackBar1_Scroll;
            trackBar2.Scroll += trackBar2_Scroll;
            trackBar3.Scroll += trackBar3_Scroll;

            trackBar1.MouseDown += (_, _) =>
            {
                isSeeking = true;
            };

            trackBar1.MouseUp += (_, _) =>
            {
                isSeeking = false;

                SeekVideo();
            };

            checkBox1.CheckedChanged -=
                checkBox1_CheckedChanged;

            checkBox1.CheckedChanged +=
                checkBox1_CheckedChanged;

            pictureBox1.Paint -=
                pictureBox1_Paint;

            pictureBox1.Paint +=
                pictureBox1_Paint;

            FormClosing -= Form1_FormClosing;

            FormClosing += Form1_FormClosing;

            uiTimer.Tick += Timer1_Tick;
        }

        // ==========================================
        // Инициализация видеоплеера
        // ==========================================

        private void InitializePlayer()
        {
            try
            {
                Core.Initialize();

                libVLC = new LibVLC(
                    "--no-video-title-show"
                );

                player = new VideoPlayer(libVLC);

                player.SetVideoFormat(
                    "RV32",
                    VideoWidth,
                    VideoHeight,
                    VideoWidth * 4
                );

                player.SetVideoCallbacks(
                    LockVideo,
                    UnlockVideo,
                    null
                );

                player.EncounteredError += (_, _) =>
                {
                    playbackError = true;
                };

                player.EndReached += (_, _) =>
                {
                    playbackEnded = true;
                };
            }
            catch (Exception ex)
            {
                label6.Text =
                    "Помилка запуску відеоплеєра.";

                MessageBox.Show(
                    ex.Message,
                    "LibVLC"
                );

                button1.Enabled = false;

                button2.Enabled = false;
            }
        }

        // ==========================================
        // Выделение памяти для видеокадра
        // ==========================================

        private IntPtr LockVideo(
            IntPtr opaque,
            IntPtr planes)
        {
            IntPtr memory =
                Marshal.AllocHGlobal(FrameSize + 31);

            IntPtr alignedMemory =
                new IntPtr(
                    (memory.ToInt64() + 31L) & ~31L
                );

            Marshal.WriteIntPtr(
                planes,
                alignedMemory
            );

            return memory;
        }

        // ==========================================
        // Получение декодированного кадра
        // ==========================================

        private void UnlockVideo(
            IntPtr opaque,
            IntPtr picture,
            IntPtr planes)
        {
            try
            {
                if (isClosing)
                {
                    return;
                }

                lock (frameLock)
                {
                    Marshal.Copy(
                        Marshal.ReadIntPtr(planes),
                        videoFrame,
                        0,
                        FrameSize
                    );

                    frameAvailable = true;
                }
            }
            finally
            {
                Marshal.FreeHGlobal(picture);
            }
        }

        // ==========================================
        // Преобразование пикселей в Bitmap
        // ==========================================

        private static Bitmap CreateBitmap(
            byte[] pixels)
        {
            Bitmap bitmap = new Bitmap(
                VideoWidth,
                VideoHeight,
                PixelFormat.Format32bppRgb
            );

            Rectangle rectangle =
                new Rectangle(
                    0,
                    0,
                    VideoWidth,
                    VideoHeight
                );

            BitmapData data =
                bitmap.LockBits(
                    rectangle,
                    ImageLockMode.WriteOnly,
                    PixelFormat.Format32bppRgb
                );

            try
            {
                Marshal.Copy(
                    pixels,
                    0,
                    data.Scan0,
                    FrameSize
                );
            }
            finally
            {
                bitmap.UnlockBits(data);
            }

            return bitmap;
        }

        // ==========================================
        // Button1 — Обрати файл
        // ==========================================

        private void button1_Click(
            object? sender,
            EventArgs e)
        {
            using var dialog = new OpenFileDialog
            {
                Title = "Оберіть відеофайл",

                Filter =
                    "Відеофайли|" +
                    "*.mp4;*.avi;*.mkv;*.mov;" +
                    "*.wmv;*.webm;*.flv;*.mpeg;" +
                    "*.mpg;*.m4v;*.ts|" +
                    "Усі файли|*.*"
            };

            if (dialog.ShowDialog(this) != DialogResult.OK)
            {
                return;
            }

            textBox1.Text = dialog.FileName;

            OpenVideo(
                dialog.FileName,
                false
            );
        }

        // ==========================================
        // Button2 — Підключити
        // ==========================================

        private void button2_Click(
            object? sender,
            EventArgs e)
        {
            string source =
                textBox1.Text.Trim();

            if (File.Exists(source))
            {
                OpenVideo(source, false);
            }
            else if (
                Uri.TryCreate(
                    source,
                    UriKind.Absolute,
                    out var url
                )
                &&
                url.Scheme is "http" or "https" or "rtsp")
            {
                OpenVideo(source, true);
            }
            else
            {
                MessageBox.Show(
                    "Введіть шлях до файлу або пряму " +
                    "адресу HTTP, HTTPS чи RTSP."
                );
            }
        }

        // ==========================================
        // Открытие видеофайла или видеопотока
        // ==========================================

        private void OpenVideo(
            string source,
            bool isStream)
        {
            if (player == null || libVLC == null)
            {
                return;
            }

            try
            {
                StopPlayback();

                ClearResults();

                media?.Dispose();

                media = null;

                media = new VideoMedia(
                    libVLC,
                    source,
                    isStream
                        ? FromType.FromLocation
                        : FromType.FromPath
                );

                player.Media = media;

                button3_Click(
                    null,
                    EventArgs.Empty
                );
            }
            catch (Exception ex)
            {
                label6.Text =
                    "Помилка відкриття відео.";

                MessageBox.Show(
                    ex.Message,
                    "Відео"
                );
            }
        }

        // ==========================================
        // Button3 — Відтворити
        // ==========================================

        private void button3_Click(
            object? sender,
            EventArgs e)
        {
            if (player == null || media == null)
            {
                label6.Text =
                    "Спочатку оберіть відео.";

                return;
            }

            if (videoPaused)
            {
                player.SetPause(false);
            }
            else if (videoStopped && !player.Play())
            {
                label6.Text =
                    "Не вдалося розпочати відтворення.";

                return;
            }

            player.Volume =
                trackBar2.Value;

            videoStopped = false;

            videoPaused = false;

            label6.Text = analysisEnabled
                ? "Виконується аналіз…"
                : "Відтворення відео…";
        }

        // ==========================================
        // Button4 — Пауза
        // ==========================================

        private void button4_Click(
            object? sender,
            EventArgs e)
        {
            if (player == null || !player.IsPlaying)
            {
                return;
            }

            if (!player.CanPause)
            {
                label6.Text =
                    "Пауза недоступна.";

                return;
            }

            player.SetPause(true);

            videoPaused = true;

            label6.Text =
                "Відтворення призупинено.";
        }

        // ==========================================
        // Button5 — Стоп
        // ==========================================

        private void button5_Click(
            object? sender,
            EventArgs e)
        {
            StopPlayback();

            label6.Text =
                "Відтворення зупинено.";
        }

        // ==========================================
        // Полная остановка воспроизведения
        // ==========================================

        private void StopPlayback()
        {
            StopAnalysis();

            videoStopped = true;

            videoPaused = false;

            isSeeking = false;

            player?.Stop();

            lock (frameLock)
            {
                frameAvailable = false;
            }

            trackBar1.Value = 0;

            trackBar1.Enabled = false;

            label1.Text = "00:00 / 00:00";

            ReplaceImage(
                pictureBox1,
                null
            );

            playbackEnded = false;

            playbackError = false;
        }

        // ==========================================
        // Button6 — Розпочати аналіз
        // ==========================================

        private void button6_Click(
            object? sender,
            EventArgs e)
        {
            if (media == null)
            {
                label6.Text =
                    "Спочатку оберіть відео.";

                return;
            }

            // Проверка интервала анализа

            if (!int.TryParse(
                    textBox2.Text,
                    out int seconds
                )
                ||
                seconds < 1
                ||
                seconds > 999)
            {
                MessageBox.Show(
                    "Введіть інтервал від 1 до 999 секунд."
                );

                return;
            }

            // Проверка наличия модели YOLO

            if (session == null &&
                !File.Exists(modelPath))
            {
                label6.Text =
                    "Оберіть файл моделі yolov8n.onnx.";

                using var dialog =
                    new OpenFileDialog
                    {
                        Title =
                            "Оберіть модель yolov8n.onnx",

                        Filter =
                            "Модель ONNX|*.onnx"
                    };

                if (dialog.ShowDialog(this) !=
                    DialogResult.OK)
                {
                    return;
                }

                try
                {
                    File.Copy(
                        dialog.FileName,
                        modelPath,
                        false
                    );
                }
                catch (Exception ex)
                {
                    MessageBox.Show(
                        ex.Message,
                        "ONNX"
                    );

                    return;
                }
            }

            // Запуск видео при необходимости

            if (videoStopped || videoPaused)
            {
                button3_Click(
                    null,
                    EventArgs.Empty
                );
            }

            if (videoStopped || videoPaused)
            {
                return;
            }

            analysisInterval = seconds;

            analysisVersion++;

            analysisEnabled = true;

            nextAnalysis = 0;

            label6.Text =
                "Виконується аналіз відео…";
        }

        // ==========================================
        // Остановка процесса анализа
        // ==========================================

        private void StopAnalysis()
        {
            analysisEnabled = false;

            analysisVersion++;

            detections.Clear();

            pictureBox1.Invalidate();
        }

        // ==========================================
        // Button7 — Зупинити аналіз
        // ==========================================

        private void button7_Click(
            object? sender,
            EventArgs e)
        {
            StopAnalysis();

            label6.Text =
                "Аналіз відео зупинено.";
        }

        // ==========================================
        // Button8 — Очистити результати
        // ==========================================

        private void button8_Click(
            object? sender,
            EventArgs e)
        {
            StopAnalysis();

            ClearResults();

            label6.Text =
                "Результати аналізу очищено.";
        }

        // ==========================================
        // Очистка результатов
        // ==========================================

        private void ClearResults()
        {
            dataGridView1.Rows.Clear();

            ResetAdvertisement();
        }

        // ==========================================
        // Button9 — Зберегти результати
        // ==========================================

        private void button9_Click(
            object? sender,
            EventArgs e)
        {
            if (dataGridView1.Rows.Count == 0)
            {
                label6.Text =
                    "Немає результатів для збереження.";

                return;
            }

            using var dialog =
                new SaveFileDialog
                {
                    Filter =
                        "Файли CSV|*.csv",

                    FileName =
                        "VideoAnalysis.csv"
                };

            if (dialog.ShowDialog(this) != DialogResult.OK)
            {
                return;
            }

            try
            {
                using var writer =
                    new StreamWriter(
                        dialog.FileName,
                        false,
                        new UTF8Encoding(true)
                    );

                // Сохранение заголовков

                writer.WriteLine(
                    string.Join(
                        ";",
                        dataGridView1.Columns
                            .Cast<DataGridViewColumn>()
                            .Select(column =>
                                EscapeCsv(
                                    column.HeaderText
                                )
                            )
                    )
                );

                // Сохранение строк таблицы

                foreach (DataGridViewRow row
                         in dataGridView1.Rows)
                {
                    if (row.IsNewRow)
                    {
                        continue;
                    }

                    writer.WriteLine(
                        string.Join(
                            ";",
                            row.Cells
                                .Cast<DataGridViewCell>()
                                .Select(cell =>
                                    EscapeCsv(
                                        cell.Value?.ToString()
                                        ?? ""
                                    )
                                )
                        )
                    );
                }

                writer.Flush();

                label6.Text =
                    "Результати збережено.";
            }
            catch (Exception ex)
            {
                MessageBox.Show(
                    ex.Message,
                    "Помилка збереження"
                );
            }
        }

        // ==========================================
        // Подготовка текста для CSV
        // ==========================================

        private static string EscapeCsv(
            string value)
        {
            return "\"" +
                   value.Replace("\"", "\"\"") +
                   "\"";
        }

        // ==========================================
        // TrackBar1 — перемотка видео
        // ==========================================

        private void trackBar1_Scroll(
            object? sender,
            EventArgs e)
        {
            if (!isSeeking)
            {
                SeekVideo();
            }
        }

        private void SeekVideo()
        {
            if (player == null ||
                !player.IsSeekable ||
                player.Length <= 0)
            {
                return;
            }

            player.Position =
                trackBar1.Value / 1000f;

            InvalidateAnalysis();
        }

        // ==========================================
        // TrackBar2 — громкость
        // ==========================================

        private void trackBar2_Scroll(
            object? sender,
            EventArgs e)
        {
            if (player != null)
            {
                player.Volume =
                    trackBar2.Value;
            }

            label2.Text =
                trackBar2.Value + "%";
        }

        // ==========================================
        // TrackBar3 — порог уверенности
        // ==========================================

        private void trackBar3_Scroll(
            object? sender,
            EventArgs e)
        {
            label3.Text =
                trackBar3.Value + "%";

            InvalidateAnalysis();
        }

        // ==========================================
        // Сброс устаревших результатов анализа
        // ==========================================

        private void InvalidateAnalysis()
        {
            analysisVersion++;

            nextAnalysis = 0;

            detections.Clear();

            pictureBox1.Invalidate();
        }

        // ==========================================
        // CheckBox1 — Показувати рамки
        // ==========================================

        private void checkBox1_CheckedChanged(
            object? sender,
            EventArgs e)
        {
            pictureBox1.Invalidate();
        }

        // ==========================================
        // Таймер обновления видео
        // ==========================================

        private void Timer1_Tick(
            object? sender,
            EventArgs e)
        {
            if (isClosing || player == null)
            {
                return;
            }

            // Обработка ошибок воспроизведения

            if (playbackError || playbackEnded)
            {
                bool failed =
                    playbackError;

                StopPlayback();

                label6.Text = failed
                    ? "Помилка відтворення."
                    : "Відтворення завершено.";

                return;
            }

            if (videoStopped)
            {
                return;
            }

            long time =
                Math.Max(0L, player.Time);

            long duration =
                player.Length;

            // Обновление текущего времени

            label1.Text =
                FormatTime(time)
                + " / "
                + (duration > 0
                    ? FormatTime(duration)
                    : "LIVE");

            trackBar1.Enabled =
                duration > 0 &&
                player.IsSeekable;

            // Обновление положения ползунка

            if (!isSeeking && duration > 0)
            {
                trackBar1.Value =
                    Math.Clamp(
                        (int)(time * 1000.0 / duration),
                        0,
                        1000
                    );
            }

            byte[]? pixels = null;

            Bitmap frame;

            lock (frameLock)
            {
                if (!frameAvailable)
                {
                    return;
                }

                frame =
                    CreateBitmap(videoFrame);

                if (analysisEnabled &&
                    pending.IsCompleted &&
                    !videoPaused &&
                    !isSeeking &&
                    Environment.TickCount64 >= nextAnalysis)
                {
                    pixels =
                        (byte[])videoFrame.Clone();
                }

                frameAvailable = false;
            }

            // Очистка устаревших рамок

            if (Environment.TickCount64 > boxesUntil)
            {
                detections.Clear();
            }

            ReplaceImage(
                pictureBox1,
                frame
            );

            if (pixels == null)
            {
                return;
            }

            // Определение времени следующего анализа

            nextAnalysis =
                Environment.TickCount64
                + analysisInterval * 1000L;

            pending =
                AnalyzeFrameAsync(
                    pixels,
                    time,
                    trackBar3.Value / 100f,
                    analysisVersion
                );
        }

        // ==========================================
        // Асинхронный анализ видеокадра
        // ==========================================

        private async Task AnalyzeFrameAsync(
            byte[] pixels,
            long time,
            float threshold,
            int version)
        {
            try
            {
                var result =
                    await Task.Run(() =>
                    {
                        // Загрузка нейронной сети

                        if (session == null)
                        {
                            using var options =
                                new SessionOptions
                                {
                                    IntraOpNumThreads = 2
                                };

                            session =
                                new InferenceSession(
                                    modelPath,
                                    options
                                );
                        }

                        return DetectObjects(
                            session,
                            pixels,
                            threshold
                        );
                    });

                // Проверка актуальности результатов

                if (isClosing ||
                    !analysisEnabled ||
                    version != analysisVersion)
                {
                    return;
                }

                detections = result;

                boxesUntil =
                    Environment.TickCount64 + 1100;

                pictureBox1.Invalidate();

                if (result.Count == 0)
                {
                    ResetAdvertisement();
                }
                else
                {
                    AddResultsToTable(
                        result,
                        time
                    );

                    SelectAdvertisement(
                        result
                    );
                }

                label6.Text =
                    $"Виявлено об'єктів: {result.Count}";
            }
            catch (Exception ex)
            {
                if (isClosing ||
                    version != analysisVersion)
                {
                    return;
                }

                StopAnalysis();

                label6.Text =
                    "Помилка аналізу відео.";

                MessageBox.Show(
                    ex.Message,
                    "Аналіз"
                );
            }
        }

        // ==========================================
        // Распознавание объектов YOLOv8
        // ==========================================

        private static List<Detection> DetectObjects(
            InferenceSession model,
            byte[] pixels,
            float threshold)
        {
            DenseTensor<float> input =
                new DenseTensor<float>(
                    new int[]
                    {
                        1,
                        3,
                        ModelSize,
                        ModelSize
                    }
                );

            var data =
                input.Buffer.Span;

            // Заполнение серых областей изображения

            data.Fill(114f / 255f);

            const int plane =
                ModelSize * ModelSize;

            // Преобразование BGR в RGB
            // Нормализация пикселей

            for (int i = 0;
                 i < VideoWidth * VideoHeight;
                 i++)
            {
                int p =
                    i + PaddingY * ModelSize;

                data[p] =
                    pixels[4 * i + 2] / 255f;

                data[p + plane] =
                    pixels[4 * i + 1] / 255f;

                data[p + 2 * plane] =
                    pixels[4 * i] / 255f;
            }

            // Передача данных нейронной сети

            using var results =
                model.Run(
                    new[]
                    {
                        NamedOnnxValue.CreateFromTensor(
                            model.InputMetadata.Keys.First(),
                            input
                        )
                    }
                );

            var output =
                results.First().AsTensor<float>();

            var dims =
                output.Dimensions;

            // Проверка формата выходных данных

            if (dims.Length != 3 ||
                dims[0] != 1 ||
                (dims[1] != 84 && dims[2] != 84))
            {
                throw new InvalidOperationException(
                    "Потрібна YOLOv8n COCO 640×640 " +
                    "без вбудованого NMS."
                );
            }

            bool transposed =
                dims[1] == 84;

            int count = transposed
                ? dims[2]
                : dims[1];

            float Read(int c, int i)
            {
                return transposed
                    ? output[0, c, i]
                    : output[0, i, c];
            }

            List<Detection> candidates =
                new List<Detection>();

            // Поиск наиболее вероятных объектов

            for (int i = 0; i < count; i++)
            {
                float best = 0;

                int id = -1;

                for (int c = 0;
                     c < objectNames.Length;
                     c++)
                {
                    float score =
                        Read(c + 4, i);

                    if (score > best)
                    {
                        best = score;

                        id = c;
                    }
                }

                if (best < threshold || id < 0)
                {
                    continue;
                }

                float x =
                    Read(0, i);

                float y =
                    Read(1, i) - PaddingY;

                float w =
                    Read(2, i) / 2;

                float h =
                    Read(3, i) / 2;

                Rectangle box =
                    Rectangle.FromLTRB(
                        Math.Clamp(
                            (int)(x - w),
                            0,
                            VideoWidth
                        ),

                        Math.Clamp(
                            (int)(y - h),
                            0,
                            VideoHeight
                        ),

                        Math.Clamp(
                            (int)(x + w),
                            0,
                            VideoWidth
                        ),

                        Math.Clamp(
                            (int)(y + h),
                            0,
                            VideoHeight
                        )
                    );

                if (box.Width > 0 &&
                    box.Height > 0)
                {
                    candidates.Add(
                        new Detection(
                            id,
                            best,
                            box
                        )
                    );
                }
            }

            return ApplyNms(candidates);
        }

        // ==========================================
        // Non-Maximum Suppression
        // Удаление повторных обнаружений
        // ==========================================

        private static List<Detection> ApplyNms(
            List<Detection> candidates)
        {
            List<Detection> selected =
                new List<Detection>();

            foreach (var item in candidates
                .OrderByDescending(x => x.Confidence)
                .Take(1000))
            {
                bool duplicate =
                    selected.Any(
                        other =>
                            other.ClassId == item.ClassId
                            &&
                            CalculateIoU(
                                other.Bounds,
                                item.Bounds
                            ) > 0.45f
                    );

                if (!duplicate)
                {
                    selected.Add(item);
                }

                if (selected.Count >= 100)
                {
                    break;
                }
            }

            return selected;
        }

        // ==========================================
        // Расчёт пересечения прямоугольников
        // Intersection over Union
        // ==========================================

        private static float CalculateIoU(
            Rectangle a,
            Rectangle b)
        {
            Rectangle overlap =
                Rectangle.Intersect(a, b);

            float area =
                overlap.Width * overlap.Height;

            float union =
                a.Width * a.Height
                + b.Width * b.Height
                - area;

            return union > 0
                ? area / union
                : 0;
        }

        // ==========================================
        // Отображение рамок вокруг объектов
        // ==========================================

        private void pictureBox1_Paint(
            object? sender,
            PaintEventArgs e)
        {
            if (!checkBox1.Checked ||
                pictureBox1.Image == null ||
                detections.Count == 0)
            {
                return;
            }

            Size size =
                pictureBox1.ClientSize;

            float scale =
                Math.Min(
                    size.Width / (float)VideoWidth,
                    size.Height / (float)VideoHeight
                );

            float dx =
                (size.Width - VideoWidth * scale) / 2;

            float dy =
                (size.Height - VideoHeight * scale) / 2;

            using var pen =
                new Pen(
                    Color.Lime,
                    2
                );

            using var font =
                new Font(
                    "Arial",
                    9,
                    FontStyle.Bold
                );

            foreach (var item in detections)
            {
                Rectangle box =
                    item.Bounds;

                float x =
                    dx + box.Left * scale;

                float y =
                    dy + box.Top * scale;

                // Отрисовка зелёной рамки

                e.Graphics.DrawRectangle(
                    pen,
                    x,
                    y,
                    box.Width * scale,
                    box.Height * scale
                );

                // Подпись распознанного объекта

                string text =
                    $"{objectNames[item.ClassId]} " +
                    $"{item.Confidence * 100:0}%";

                SizeF extent =
                    e.Graphics.MeasureString(
                        text,
                        font
                    );

                x = Math.Max(
                    0,
                    Math.Min(
                        x,
                        size.Width - extent.Width
                    )
                );

                y = Math.Max(
                    0,
                    y - extent.Height
                );

                // Фон подписи

                e.Graphics.FillRectangle(
                    Brushes.Black,
                    x,
                    y,
                    extent.Width,
                    extent.Height
                );

                // Название и уверенность

                e.Graphics.DrawString(
                    text,
                    font,
                    Brushes.Lime,
                    x,
                    y
                );
            }
        }

        // ==========================================
        // Определение категории объекта
        // ==========================================

        private static string GetCategory(int id)
        {
            return id switch
            {
                0 =>
                    "Люди",

                1 =>
                    "Велоспорт",

                2 or 3 or 5 or 7 =>
                    "Автомобілі",

                4 or 6 or 8 or 28 =>
                    "Подорожі",

                >= 9 and <= 13 =>
                    "Місто",

                >= 14 and <= 23 =>
                    "Тварини",

                >= 24 and <= 27 =>
                    "Одяг та аксесуари",

                >= 29 and <= 38 =>
                    "Спорт",

                >= 39 and <= 41 =>
                    "Напої",

                >= 42 and <= 45 =>
                    "Кухня",

                >= 46 and <= 55 =>
                    "Їжа",

                (>= 56 and <= 61) or 75 =>
                    "Дім",

                >= 62 and <= 67 =>
                    "Електроніка",

                >= 68 and <= 72 =>
                    "Побутова техніка",

                73 =>
                    "Книги",

                74 =>
                    "Аксесуари",

                76 =>
                    "Канцелярія",

                77 =>
                    "Іграшки",

                78 or 79 =>
                    "Особиста гігієна",

                _ =>
                    "Інше"
            };
        }

        // ==========================================
        // Добавление результатов в таблицу
        // ==========================================

        private void AddResultsToTable(
            List<Detection> results,
            long time)
        {
            foreach (var group in results
                .GroupBy(x => x.ClassId))
            {
                float confidence =
                    group.Average(
                        x => x.Confidence
                    );

                dataGridView1.Rows.Add(
                    FormatTime(time),

                    GetCategory(group.Key),

                    objectNames[group.Key],

                    group.Count(),

                    $"{confidence * 100:0.0}%"
                );
            }

            // Автоматическая прокрутка таблицы

            if (dataGridView1.Rows.Count > 0)
            {
                dataGridView1
                    .FirstDisplayedScrollingRowIndex =
                        dataGridView1.Rows.Count - 1;
            }

            dataGridView1.ClearSelection();
        }

        // ==========================================
        // Каталог рекламных предложений
        // ==========================================

        private static readonly (
            string Category,
            string Title,
            string File
        )[] ads =
        {
            (
                "Велоспорт",
                "Велосипеди та аксесуари",
                "bicycle"
            ),

            (
                "Автомобілі",
                "Автомобільні товари",
                "car"
            ),

            (
                "Подорожі",
                "Туристичні подорожі",
                "travel"
            ),

            (
                "Місто",
                "Міські сервіси",
                "city"
            ),

            (
                "Тварини",
                "Товари для тварин",
                "animals"
            ),

            (
                "Одяг та аксесуари",
                "Модний одяг",
                "clothes"
            ),

            (
                "Спорт",
                "Спортивні товари",
                "sport"
            ),

            (
                "Напої",
                "Прохолодні напої",
                "drinks"
            ),

            (
                "Кухня",
                "Кухонне приладдя",
                "kitchen"
            ),

            (
                "Їжа",
                "Доставка їжі",
                "food"
            ),

            (
                "Дім",
                "Меблі та декор",
                "home"
            ),

            (
                "Електроніка",
                "Комп'ютерна техніка",
                "electronics"
            ),

            (
                "Побутова техніка",
                "Техніка для дому",
                "appliances"
            ),

            (
                "Книги",
                "Книжковий магазин",
                "books"
            ),

            (
                "Аксесуари",
                "Стильні годинники",
                "accessories"
            ),

            (
                "Канцелярія",
                "Канцелярські товари",
                "stationery"
            ),

            (
                "Іграшки",
                "Дитячі іграшки",
                "toys"
            ),

            (
                "Особиста гігієна",
                "Засоби догляду",
                "care"
            )
        };

        // ==========================================
        // Автоматический подбор рекламы
        // ==========================================

        private void SelectAdvertisement(
            List<Detection> results)
        {
            double[] video =
                new double[ads.Length];

            // Формирование вектора видеоконтента

            foreach (var item in results)
            {
                int index =
                    Array.FindIndex(
                        ads,
                        ad => ad.Category ==
                              GetCategory(item.ClassId)
                    );

                if (index >= 0)
                {
                    video[index] +=
                        item.Confidence;
                }
            }

            int best = -1;

            double maxScore = 0;

            // Сравнение с рекламными предложениями

            for (int i = 0; i < ads.Length; i++)
            {
                double[] vector =
                    new double[ads.Length];

                vector[i] = 1;

                double score =
                    CosineSimilarity(
                        video,
                        vector
                    );

                if (score > maxScore)
                {
                    maxScore = score;

                    best = i;
                }
            }

            // Проверка наличия подходящей рекламы

            if (best < 0)
            {
                ResetAdvertisement();

                return;
            }

            var selected = ads[best];

            if (currentAdvertisement == selected.File)
            {
                return;
            }

            label4.Text =
                "Категорія — " + selected.Category;

            label5.Text =
                selected.Title;

            LoadAdvertisement(
                selected.Category,
                selected.Title,
                selected.File
            );

            currentAdvertisement =
                selected.File;
        }

        // ==========================================
        // Косинусное сходство
        // ==========================================

        private static double CosineSimilarity(
            double[] a,
            double[] b)
        {
            double dot = 0;

            double aa = 0;

            double bb = 0;

            for (int i = 0; i < a.Length; i++)
            {
                dot += a[i] * b[i];

                aa += a[i] * a[i];

                bb += b[i] * b[i];
            }

            if (aa == 0 || bb == 0)
            {
                return 0;
            }

            return dot / Math.Sqrt(aa * bb);
        }

        // ==========================================
        // Загрузка рекламных изображений
        // ==========================================

        private void LoadAdvertisement(
            string category,
            string title,
            string file)
        {
            string[] extensions =
            {
                ".png",
                ".jpg",
                ".jpeg",
                ".bmp"
            };

            foreach (var extension in extensions)
            {
                string path =
                    Path.Combine(
                        AppContext.BaseDirectory,
                        "Ads",
                        file + extension
                    );

                if (!File.Exists(path))
                {
                    continue;
                }

                try
                {
                    using var image =
                        Image.FromFile(path);

                    ReplaceImage(
                        pictureBox2,
                        new Bitmap(image)
                    );

                    return;
                }
                catch (Exception ex)
                    when (ex is ArgumentException
                          or IOException
                          or OutOfMemoryException)
                {
                    // Повреждённое изображение пропускаем
                }
            }

            // Если изображение отсутствует,
            // создаём рекламный баннер

            ReplaceImage(
                pictureBox2,
                CreateAdvertisementBanner(
                    category,
                    title
                )
            );
        }

        // ==========================================
        // Автоматическое создание рекламного баннера
        // ==========================================

        private static Bitmap CreateAdvertisementBanner(
            string category,
            string title)
        {
            Bitmap banner =
                new Bitmap(640, 360);

            using Graphics graphics =
                Graphics.FromImage(banner);

            graphics.SmoothingMode =
                SmoothingMode.AntiAlias;

            // Выбор цвета рекламного баннера

            Color color = category switch
            {
                "Спорт" =>
                    Color.ForestGreen,

                "Їжа" =>
                    Color.DarkOrange,

                "Автомобілі" =>
                    Color.SteelBlue,

                "Електроніка" =>
                    Color.RoyalBlue,

                "Тварини" =>
                    Color.Sienna,

                "Подорожі" =>
                    Color.Teal,

                "Книги" =>
                    Color.DarkRed,

                _ =>
                    Color.DarkSlateBlue
            };

            using var brush =
                new LinearGradientBrush(
                    new Rectangle(
                        0,
                        0,
                        640,
                        360
                    ),

                    color,

                    Color.FromArgb(
                        20,
                        30,
                        50
                    ),

                    45f
                );

            graphics.FillRectangle(
                brush,
                0,
                0,
                640,
                360
            );

            // Настройка шрифтов

            using var font =
                new Font(
                    "Arial",
                    26,
                    FontStyle.Bold
                );

            using var small =
                new Font(
                    "Arial",
                    17
                );

            using var format =
                new StringFormat
                {
                    Alignment =
                        StringAlignment.Center,

                    LineAlignment =
                        StringAlignment.Center
                };

            // Заголовок рекламы

            graphics.DrawString(
                "РЕКЛАМА",
                small,
                Brushes.White,

                new RectangleF(
                    20,
                    20,
                    600,
                    60
                ),

                format
            );

            // Название рекламного предложения

            graphics.DrawString(
                title,
                font,
                Brushes.White,

                new RectangleF(
                    20,
                    80,
                    600,
                    170
                ),

                format
            );

            // Название категории

            graphics.DrawString(
                category,
                small,
                Brushes.White,

                new RectangleF(
                    20,
                    260,
                    600,
                    70
                ),

                format
            );

            return banner;
        }

        // ==========================================
        // Очистка рекламного блока
        // ==========================================

        private void ResetAdvertisement()
        {
            currentAdvertisement = "";

            label4.Text =
                "Категорія не визначена";

            label5.Text =
                "Рекламу не підібрано";

            ReplaceImage(
                pictureBox2,
                null
            );
        }

        // ==========================================
        // Замена изображения
        // Освобождение занятой памяти
        // ==========================================

        private static void ReplaceImage(
            PictureBox box,
            Image? next)
        {
            Image? old = box.Image;

            box.Image = next;

            old?.Dispose();
        }

        // ==========================================
        // Форматирование времени видеозаписи
        // ==========================================

        private static string FormatTime(
            long milliseconds)
        {
            TimeSpan time =
                TimeSpan.FromMilliseconds(
                    Math.Max(
                        0L,
                        milliseconds
                    )
                );

            if (time.TotalHours >= 1)
            {
                return
                    $"{(int)time.TotalHours:00}:" +
                    $"{time.Minutes:00}:" +
                    $"{time.Seconds:00}";
            }

            return
                $"{time.Minutes:00}:" +
                $"{time.Seconds:00}";
        }

        // ==========================================
        // Закрытие главной формы
        // ==========================================

        private async void Form1_FormClosing(
            object? sender,
            FormClosingEventArgs e)
        {
            if (allowClose)
            {
                return;
            }

            e.Cancel = true;

            if (isClosing)
            {
                return;
            }

            isClosing = true;

            Enabled = false;

            uiTimer.Stop();

            label6.Text =
                "Завершення роботи…";

            // Ожидание завершения текущего анализа

            await Task.Yield();

            await pending;

            ReleaseResources();

            allowClose = true;

            Close();
        }

        // ==========================================
        // Освобождение ресурсов программы
        // ==========================================

        private void ReleaseResources()
        {
            player?.Stop();

            player?.Dispose();

            media?.Dispose();

            libVLC?.Dispose();

            session?.Dispose();

            uiTimer.Dispose();

            ReplaceImage(
                pictureBox1,
                null
            );

            ReplaceImage(
                pictureBox2,
                null
            );
        }
    }
}